"""Compare long prompt blocks and their undo points to a scalar pass on GB10."""
import os
import unittest

from bench.prefill import prompt
from trepannink.native import Decoder


@unittest.skipUnless(os.getenv("TREPANNINK_NUMERIC_MODEL"), "opt-in long CUDA prefill test")
class LongPrefillTests(unittest.TestCase):
    def test_prefill_and_rewind(self):
        ids = prompt()
        with Decoder(os.environ["TREPANNINK_NUMERIC_MODEL"], 2049, head_dtype="float32",
                     block_prefill=True, release_file_cache=True) as d:
            d.reset()
            expected = {}
            for n, token in enumerate(ids, 1):
                if n not in (1024, 2048):
                    d.step(token, predict=False)
                    continue
                decision = d.step(token)[:2]
                d._check(d.lib.ink_save_prefix(d.handle))
                expected[n] = (decision, d.step(11)[:2])
                d._check(d.lib.ink_restore_prefix(d.handle))
            opts = dict(steps=1, pipeline=True, incremental=True, stop_ids=())
            # Longest first so a shorter cached prefix cannot be reused.
            for n, (decision, probe) in reversed(expected.items()):
                d.reset()
                prefix = ids[:n]
                # A fresh batched decision, a changed final token and a
                # restoration of the original must agree with one-token steps.
                row, = d.generate(prefix, **opts)
                self.assertEqual(d.cached_tokens, 0)
                self.assertTrue((row.token, row.payload) == decision)
                list(d.generate(prefix[:-1] + [0], **opts))
                self.assertEqual(d.cached_tokens, n-1)
                restored, = d.generate(prefix, **opts)
                self.assertEqual(d.cached_tokens, n-1)
                self.assertTrue((restored.token, restored.payload) == decision)
                extended, = d.generate(prefix+[11], **opts)
                self.assertEqual(d.cached_tokens, n)
                self.assertTrue((extended.token, extended.payload) == probe)
