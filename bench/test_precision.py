"""CPU-only fixtures for the paired output-head diagnostic."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import numpy as np

from bench import precision as p


def words(values):
    # Fixtures consist of numbers exactly representable in BF16.
    return (np.asarray(values, "<f4").view("<u4") >> 16).astype("<u2")


def shard(root):
    # Ignore leading bytes and one padded row that would otherwise dominate.
    w = words([[1, 0], [1, 1/512], [-2, 1], [100, 100]])
    header = json.dumps({"model.llm.unembed.weight": {
        "dtype": "BF16", "shape": list(w.shape), "data_offsets": [8, 8+w.nbytes]}}).encode()
    (root / p._SHARD).write_bytes(struct.pack("<Q", len(header))+header+bytes(8)+w.tobytes())


class FakeDecoder:
    def __init__(self, dtype, active, calls, corrupt=False):
        self.dtype, self.active, self.calls = dtype, active, calls
        self.corrupt = corrupt

    def __enter__(self):
        if self.active:
            raise AssertionError("opened both decoders at once")
        self.active.append(self.dtype)
        return self

    def __exit__(self, *exc):
        self.active.pop()

    def reset(self):
        self.calls.append((self.dtype, []))

    def step(self, token, *, step, debug):
        if not debug or step != len(self.calls[-1][1]):
            raise AssertionError("expected sequential debug capture")
        self.calls[-1][1].append(token)
        states = np.zeros((338, 2), dtype="<u2")
        states[-1] = words([1, 1])
        rounded = self.dtype == "bfloat16"
        if self.corrupt and rounded:
            # A sign change on an internal zero still violates byte equality.
            states[12, 0] = 0x8000
        dots = np.array([1, 1 if rounded else 1+1/512, -1])
        logits = (30*np.tanh(dots/30)).astype("<f4")
        payload = states[[126, 210, 294]].tobytes()+logits.tobytes()
        return int(logits.argmax()), payload, states


class PrecisionTest(unittest.TestCase):
    def test_forced_inputs_and_limit(self):
        self.assertEqual(p.inputs(0), (11, 22, 33, 11, 220, 15, 13, 20, 33, 11))
        self.assertEqual(p.inputs(246)[:50], p.inputs(40))
        for n in (-1, 247):
            with self.assertRaises(ValueError):
                p.inputs(n)

    def test_bf16_no_double_rounding(self):
        mid = 1 + 2**-8
        x = np.array([mid, -mid, mid+2**-30, mid+2**-7, 2**-134, 2**-133])
        np.testing.assert_array_equal(p.rounded(x), [1, -1, 1+2**-7, 1+2**-6, 0, 2**-133])

    def test_tied_logits_and_tv(self):
        self.assertEqual(p.top(np.array([1., 3., 3., 3.])), [1, 2, 0., 3])
        self.assertAlmostEqual(p.tv(np.log([.2, .8]), np.log([.4, .6])), .2)

    def test_reference_allows_bf16_midpoint_but_checks_nonleaders(self):
        state = words([[1, 1]])
        weight = words([[3, 0], [1, 1/256], [-1, 0]])
        # Simulate an FP32 sum on the high side of an exact midpoint.
        dots = np.array([[[3, 1+1/256, -1]], [[3, 1+1/128, -1]]])
        scores = (30*np.tanh(dots / 30)).astype(np.float32)
        pre, post, n = p.reference(weight, state, scores, chunk=2)
        self.assertEqual(n.tolist(), [1])
        self.assertGreater(pre[0, 1], post[0, 1])
        self.assertAlmostEqual(post[0, 1], 30*np.tanh(1/30))
        with self.assertRaisesRegex(RuntimeError, "bfloat16"):
            p.reference(weight, state, np.stack([scores[0], scores[0]]))
        for arm in range(2):
            bad = scores.copy()
            bad[arm, 0, -1] += .01
            with self.assertRaises(RuntimeError):
                p.reference(weight, state, bad)

    def test_cli_one_owner_full_vocabulary_and_extended_run(self):
        calls, active, out = [], [], io.StringIO()
        def create(root, capacity, *, head_dtype):
            self.assertEqual(capacity, 35)
            return FakeDecoder(head_dtype, active, calls)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            shard(Path(folder))
            args = ["precision", folder, "--extra", "25"]
            with mock.patch.multiple(p, WIDTH=2, VOCAB=3, Decoder=create), \
                    mock.patch("sys.argv", args), redirect_stdout(out):
                p.main()
            self.assertNotIn(folder, out.getvalue())
        report = json.loads(out.getvalue())
        self.assertFalse(active)
        self.assertEqual([x[0] for x in calls], ["float32", "bfloat16"])
        self.assertEqual(calls[0][1], calls[1][1])
        self.assertEqual(calls[0][1][:10], list(p.FORCED))
        self.assertTrue(report["identical_debug"])
        self.assertEqual(report["changed_winners"], 35)
        self.assertEqual(report["tied_positions"], {"fp32": 0, "bf16": 35})
        self.assertEqual(len(report["fixed"]), 10)
        self.assertGreater(report["max_tv"], 0)
        self.assertLess(max(report["max_error"]), 1e-6)

    def test_top_five_uses_lower_ids_at_both_boundaries(self):
        r = np.asarray([1., 2., 1., 3., 3., 1., 1.])
        self.assertEqual(p.leaders(r), [3, 4, 1, 0, 2])

    def test_bitwise_debug_mismatch_is_fatal(self):
        calls, active = [], []
        def create(root, capacity, *, head_dtype):
            return FakeDecoder(head_dtype, active, calls, corrupt=True)
        with mock.patch.multiple(p, WIDTH=2, VOCAB=3, Decoder=create):
            with self.assertRaisesRegex(RuntimeError, "hidden state mismatch at position 0"):
                p.capture(None, [1])
        self.assertFalse(active)
