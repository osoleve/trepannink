"""GB10 opt-in. Compare all prompt block sizes against scalar evaluation."""
import os
import unittest

import numpy as np

from trepannink.lanes import Lanes
from trepannink.native import Decoder


@unittest.skipUnless(os.getenv("TREPANNINK_NUMERIC_MODEL"), "opt-in release CUDA block tests")
class PromptTests(unittest.TestCase):
    def test_graphs_pairs_edits_and_lanes(self):
        ids = [11 + (i * 457) % 1049 for i in range(70)]
        lengths = (7, 8, 9, 13, 16, 23, 24, 31, 32, 33, 40, 48, 56, 63)
        with Decoder(os.environ["TREPANNINK_NUMERIC_MODEL"], 72, head_dtype="float32",
                     block_prefill=True) as d:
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
            for n, m in ((8, 24), (16, 8), (24, 16), (40, 56), (48, 48)):
                lanes.reset(0)
                lanes.reset(1)
                lanes.prefill(0, ids[:n], 17)
                lanes.prefill(1, ids[:m], 23)
                actual = lanes.step({0: (ids[n], 17, 0, True), 1: (ids[m], 23, 0, True)})
                self.assertTrue(actual[0] == serial[n] and actual[1] == serial[m], f"lanes at {n},{m}")
