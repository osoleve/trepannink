"""GB10 opt-in. Compare all prompt block sizes against scalar evaluation."""
import os
import unittest

import numpy as np

from trepannink.lanes import Lanes
from trepannink.native import Decoder
from trepannink.sampling import Settings


@unittest.skipUnless(os.getenv("TREPANNINK_NUMERIC_MODEL"), "opt-in release CUDA block tests")
class PromptTests(unittest.TestCase):
    def test_graphs_pairs_edits_and_lanes(self):
        ids = [11 + (i * 457) % 1049 for i in range(70)]
        lengths = (*range(1, 34), 40, 48, 56, 63, 64, 65)
        with Decoder(os.environ["TREPANNINK_NUMERIC_MODEL"], 72, head_dtype="float32",
                     block_prefill=True, release_file_cache=True) as d:
            d.reset()
            serial = {}
            for i, token in enumerate(ids):
                if i in lengths:
                    serial[i] = d.step(token)[:2]
                else:
                    d.step(token, predict=False)
            for n in lengths:
                d.reset()
                d._prefill(ids[:n])
                self.assertTrue(d.step(ids[n])[:2] == serial[n], f"block at {n}")
                for pipeline in (False, True):
                    row, = d.generate(ids[:n+1], steps=1, pipeline=pipeline)
                    self.assertTrue((row.token, row.payload) == serial[n], f"decision at {n}")

            # One scalar and one paired publication share the final row addresses.
            d.reset()
            _, payload, rows = d.step(11, debug=True, edit=(2, np.ones(2304, dtype=np.float32)))
            self.assertTrue(payload[:13824] == rows[[126, 210, 294]].tobytes())
            d.reset()
            first = d.step(11)[:2]
            second = d.step(first[0])[:2]
            d.reset()
            self.assertTrue(d._verify_pair(11, first[0], 2, 0) == [first, second])
            d.reset()
            stream = d.generate(ids[:14], steps=7, pipeline=True, stop_ids=())
            record = next(stream)
            stream.close()
            self.assertTrue((record.token, record.payload) == serial[13])
            d.reset()
            lanes = Lanes(d)
            for n, m in ((5, 6), (13, 17), (8, 24), (16, 8), (24, 16), (40, 56), (48, 48)):
                lanes.reset(0)
                lanes.reset(1)
                lanes.prefill(0, ids[:n], 17)
                lanes.prefill(1, ids[:m], 23)
                actual = lanes.step({0: (ids[n], 17, 0, True), 1: (ids[m], 23, 0, True)})
                self.assertTrue(actual[0] == serial[n] and actual[1] == serial[m], f"lanes at {n},{m}")

    def test_snapshot_forks_and_window_wrap(self):
        ids = [11 + (i * 457) % 1049 for i in range(1054)]
        with Decoder(os.environ["TREPANNINK_NUMERIC_MODEL"], len(ids), head_dtype="float32",
                     paired_prefill=False, release_file_cache=True) as d:
            # A single scalar run covers both sides of the 1,024-row window.
            expected = {}
            lengths = (2, 5, 6, 9, 14, 17, 18, 25, 32, 33, 34, 1024, 1025, 1026, 1054)
            for i, t in enumerate(ids):
                if i+1 in lengths:
                    expected[i+1] = d.step(t)[:2]
                else:
                    d.step(t, predict=False)
            d.block_prefill = True
            for n in lengths:
                if n == 1024:
                    d.save_prefix(ids[:1010])
                d.reset()  # Keep only the explicit pre-token snapshot.
                fork = ids[:n-1] + [11992]
                opts = dict(steps=1, incremental=True, pipeline=True, stop_ids=())
                list(d.generate(fork, **opts))
                row, = d.generate(ids[:n], **opts)
                self.assertEqual(d.cached_tokens, n-1)
                self.assertTrue((row.token, row.payload) == expected[n], f"fork at {n}")

            # A stop or disconnect after decision zero leaves two queued
            # predictions. Fork the *new* pre-token snapshot, without reset,
            # at the first wrapped slot. None of that tail may survive.
            opts = dict(steps=4, request=99, stop_ids=())
            d.block_prefill = False
            fresh = list(d.generate(ids[:1025], **opts))
            d.block_prefill = True
            for disconnect in (True, False):
                d.save_prefix(ids[:1010])
                changed = ids[:1024] + [11992]
                stream = d.generate(changed, steps=5, incremental=True, request=98,
                                    pipeline=True, stop_ids=() if disconnect else range(200058))
                next(stream)
                if disconnect:
                    stream.close()
                else:
                    self.assertEqual(list(stream), [])
                actual = list(d.generate(ids[:1025], incremental=True, pipeline=True, **opts))
                self.assertEqual(d.cached_tokens, 1024)
                self.assertTrue(actual == fresh)

            # Restore a known prefix after a client disconnect with unconsumed
            # predictions. The next input is sampled and has a new request ID.
            d.save_prefix(ids[:8])
            stream = d.generate(ids[:14], steps=7, reuse=True, pipeline=True, stop_ids=())
            next(stream)
            stream.close()
            opts = dict(steps=4, request=2**63+7, settings=Settings(.65, .95), stop_ids=())
            actual = list(d.generate(ids[:14], reuse=True, **opts))
            self.assertEqual(d.cached_tokens, 8)
            d.block_prefill = False
            baseline = list(d.generate(ids[:14], **opts))
            self.assertTrue(actual == baseline)
