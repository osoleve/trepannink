"""Run on CPU with unittest. No model files, network or Transformers needed."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from trepannink import loop

try:
    import torch
except ModuleNotFoundError:
    torch = None


def toy_model():
    class TextModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(loop_num_passes=3)
            self.layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(24))

        def forward(self, input_ids, use_cache, cache=None):
            assert use_cache == (cache is not None)
            assert torch.is_inference_mode_enabled()
            if use_cache:
                cache.append(input_ids.tolist())
            base = torch.stack((input_ids, input_ids + 1), dim=-1).bfloat16()
            message = 0
            for _ in range(self.config.loop_num_passes):
                stage = self.layers[6](base)
                message = self.layers[17](stage + message + 1)
            return SimpleNamespace(last_hidden_state=message * 2)

    return SimpleNamespace(
        model=SimpleNamespace(language_model=TextModel()),
        lm_head=lambda x: torch.cat((x, x.sum(dim=-1, keepdim=True)), dim=-1),
        logit_softcap=lambda x: x / 10,
    )


@unittest.skipIf(torch is None, "CPU tests require PyTorch")
class LoopTest(unittest.TestCase):
    def setUp(self):
        self.model = toy_model()
        self.net = self.model.model.language_model
        self.tokens = torch.tensor([1, 2, 3])

    def test_native_matches_uninstrumented_model_and_full_head(self):
        with torch.inference_mode():
            raw = self.net(input_ids=self.tokens[None], use_cache=False)
            last = raw.last_hidden_state[0, -1:]
            expected = self.model.logit_softcap(self.model.lm_head(last).float())
        trace = loop.forward(self.model, self.tokens)
        self.assertEqual(trace.stage_input.tolist(), [[3, 4]])
        self.assertEqual(trace.passes.tolist(), [[[4, 5]], [[8, 10]], [[12, 15]]])
        self.assertTrue(torch.equal(trace.final, last))
        self.assertTrue(torch.equal(trace.logits, expected))
        self.assertEqual(trace.logits.dtype, torch.float32)
        for tensor in (trace.stage_input, trace.passes, trace.final):
            self.assertEqual(tensor.dtype, torch.bfloat16)
            self.assertTrue(tensor.is_contiguous())

    def test_native_head_receives_final_and_bypasses_eager_head(self):
        expected = loop.forward(self.model, self.tokens)
        weight = object()
        self.model.lm_head = SimpleNamespace(weight=weight)
        def custom(final, item):
            self.assertIs(item, weight)
            self.assertTrue(torch.equal(final, expected.final))
            return expected.logits, expected.logits.argmax(-1).int()
        actual = loop.forward(self.model, self.tokens, head=custom)
        self.assertTrue(torch.equal(actual.logits, expected.logits))
        self.assertTrue(torch.equal(actual.passes, expected.passes))
        self.assertEqual(actual.greedy.item(), int(expected.logits.argmax()))

    def test_experimental_depth_prefix_and_no_op(self):
        def observe(pass_no, selected):
            selected.zero_()  # No returned replacement. Must not affect inference.

        native = loop.forward(self.model, self.tokens, positions=[2, 0])
        trace = loop.forward(self.model, self.tokens[None], depth=5, positions=[2, 0],
                             intervene=observe)
        self.assertEqual(trace.stage_input.tolist(), [[3, 4], [1, 2]])
        self.assertTrue(torch.equal(trace.passes[:3], native.passes))
        self.assertEqual(trace.passes[-1].tolist(), [[20, 25], [10, 15]])
        self.assertEqual(self.net.config.loop_num_passes, 3)

    def test_native_cache_prefill_decode_and_depth_guard(self):
        cache = []
        loop.forward(self.model, self.tokens[:2], cache=cache)
        decoded = loop.forward(self.model, self.tokens[2:], cache=cache)
        reference = loop.forward(self.model, self.tokens)
        self.assertTrue(torch.equal(decoded.logits, reference.logits))
        self.assertTrue(torch.equal(decoded.passes, reference.passes))
        with self.assertRaisesRegex(ValueError, "native depth"):
            loop.forward(self.model, self.tokens, cache=cache, depth=2)
        self.assertEqual(cache, [[[1, 2]], [[3]]])

    def test_intervention_propagates_only_at_selected_positions(self):
        calls = []
        full = []

        def change(pass_no, selected):
            calls.append(pass_no)
            if pass_no == 1:
                return selected + 5
            if pass_no == 3:
                return selected * 2

        # Observe all positions before the final pass edit, including omitted rows.
        handle = self.net.layers[17].register_forward_hook(
            lambda module, args, out: full.append(out.clone()))
        self.addCleanup(handle.remove)
        trace = loop.forward(self.model, self.tokens, positions=[1], intervene=change)
        self.assertEqual(calls, [1, 2, 3])
        self.assertEqual(full[-1].tolist(), [[[6, 9], [14, 17], [12, 15]]])
        self.assertEqual(trace.passes.tolist(), [[[8, 9]], [[11, 13]], [[28, 34]]])
        self.assertEqual(trace.final.tolist(), [[56, 68]])

    def test_cleanup_on_error(self):
        def abort(pass_no, selected):
            raise RuntimeError("stop")

        with self.assertRaisesRegex(RuntimeError, "stop"):
            loop.forward(self.model, self.tokens, depth=1, intervene=abort)
        with self.assertRaisesRegex(ValueError, "Replacement"):
            loop.forward(self.model, self.tokens, depth=2, intervene=lambda n, x: x.float())
        self.assertEqual(self.net.config.loop_num_passes, 3)
        self.assertFalse(self.net.layers[6]._forward_pre_hooks)
        self.assertFalse(self.net.layers[17]._forward_hooks)
        self.assertEqual(loop.forward(self.model, self.tokens).final.tolist(), [[24, 30]])

    def test_reject_invalid_requests(self):
        for kwargs in ({"depth": 0}, {"depth": True}, {"positions": []},
                       {"positions": [-1]}, {"positions": [3]}, {"positions": [1, 1]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                loop.forward(self.model, self.tokens, **kwargs)
        for tokens in (self.tokens.repeat(2, 1), self.tokens[:0], self.tokens.float()):
            with self.assertRaises(ValueError):
                loop.forward(self.model, tokens)


class CheckpointTest(unittest.TestCase):
    def test_local_only(self):
        with self.assertRaises(FileNotFoundError):
            loop.load_model("missing-repository/nonexistent-checkpoint")

    def test_reject_redirected_shard_and_mismatched_weights(self):
        root = Path("synthetic-model")
        config = next(iter(loop._WEIGHTS_BY_CONFIG))
        with patch.object(loop, "_digest", side_effect=[config, loop._TOKENIZER]), \
                patch.object(Path, "read_bytes", return_value=b'{"weight_map":{"w":"other"}}'):
            with self.assertRaisesRegex(ValueError, "shard mapping"):
                loop._verify_checkpoint(root)
        index = b'{"weight_map":{"w":"model-00001-of-00001.safetensors"}}'
        with patch.object(loop, "_digest", side_effect=[config, loop._TOKENIZER, "bad"]), \
                patch.object(Path, "read_bytes", return_value=index):
            with self.assertRaisesRegex(ValueError, "Wrong weights"):
                loop._verify_checkpoint(root)


if __name__ == "__main__":
    unittest.main()
