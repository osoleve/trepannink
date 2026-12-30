"""CUDA release check for tensor prefill, snapshot edits and graph reuse."""
import os
import unittest

from bench.prefill import prompt
from trepannink.native import Decoder


@unittest.skipUnless(os.getenv("TREPANNINK_NUMERIC_MODEL"), "opt-in tensor prefill test")
class TensorPrefillTests(unittest.TestCase):
    def test_snapshot_and_shape_reuse(self):
        ids = prompt() + [0, 1, 12, 7] * 9
        with Decoder(os.environ["TREPANNINK_NUMERIC_MODEL"], 2112, head_dtype="float32",
                     block_prefill=True, release_file_cache=True,
                     prefill_window=2048, mma_attention=True) as d:
            # Stop with two predictions in flight, change the last ID and
            # compare to a cold request with that same final ID. Cross the
            # short dispatch, projection, KV and expert window boundaries.
            for n in (7, 8, 9, 14, 16, 17, 31, 32, 33, 63, 64, 65, 96, 127,
                      511, 512, 513, 544, 1023, 1024, 1025, 2047, 2048, 2049, 2080):
                opts = dict(steps=3, pipeline=True, incremental=True, stop_ids=())
                d.reset()
                d._prefix = None
                partial = d.generate(ids[:n-1] + [12345], **opts)
                next(partial)
                partial.close()
                restored = list(d.generate(ids[:n], **opts))
                self.assertEqual(d.cached_tokens, n-1)
                d.reset()
                d._prefix = None
                cold = list(d.generate(ids[:n], **opts))
                self.assertEqual(d.cached_tokens, 0)
                self.assertTrue(cold == restored, f"fork at {n}")
                # Direct prefill can use a different summation order from
                # incremental. Compare it with itself after graph capture.
                opts["incremental"] = False
                direct = list(d.generate(ids[:n], **opts))
                self.assertTrue(direct == list(d.generate(ids[:n], **opts)), f"graph at {n}")
