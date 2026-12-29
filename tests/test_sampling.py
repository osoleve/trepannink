"""CPU tests for the reversible part of a decision."""
import unittest

import numpy as np
import torch

from trepannink.engine import ROW_BYTES, VOCAB, Record, generate
from trepannink.sampling import Settings, distribution


class DecisionTest(unittest.TestCase):
    def test_stratified_branches_and_tie_break(self):
        logits = torch.zeros(4)
        d = distribution(logits, Settings(temperature=1, top_p=.5))
        self.assertEqual(d.ids.tolist(), [0, 1])
        self.assertEqual(d.sample([0., .499, .5, .99]).tolist(), [0, 0, 1, 1])
        self.assertEqual(len(d.sample(torch.arange(16) / 16)), 16)
        self.assertEqual(distribution(logits, Settings(0)).sample([0, .9]).tolist(), [0, 0])

    def test_nucleus_includes_crossing_token(self):
        d = distribution(torch.tensor([.3, .1, .6]).log(), Settings(1, .8))
        self.assertEqual(d.ids.tolist(), [2, 0])
        self.assertAlmostEqual(d.cdf[0].item(), 2/3)
        self.assertEqual(d.cdf[-1].item(), 1)
        self.assertEqual(d.sample([1 - 2**-53]).item(), 0)

    def test_reject_invalid_inputs(self):
        for t, p in [(-.1, 1), (1, 0), (1, 1.1), (float("nan"), 1)]:
            with self.assertRaises(ValueError):
                Settings(t, p)
        for v in [[], [float("inf")], [float("nan")], [[1.]]]:
            with self.assertRaises(ValueError):
                distribution(torch.tensor(v), Settings())
        d = distribution(torch.tensor([1., 3.]), Settings())
        for u in [[], [-.1], [1.], [float("nan")], .1]:
            with self.assertRaises(ValueError):
                d.sample(u)

    def test_record_bytes(self):
        raw = np.arange(3*2304, dtype="<u2").tobytes() + np.arange(VOCAB, dtype="<f4").tobytes()
        self.assertEqual(len(raw), ROW_BYTES)
        a, b = Record(0, 0, 0, "", Settings(), 0, 0., 0, raw, 1, "none").arrays()
        self.assertEqual(a.shape, (3, 2304))
        self.assertEqual(a[-1, -1], 3*2304-1)
        self.assertEqual(b.shape, (VOCAB,))
        self.assertEqual(b[-1], VOCAB-1)
        self.assertFalse(a.flags.writeable or b.flags.writeable)

    def test_validation_before_gpu(self):
        for ids in [[], [True], [VOCAB], [-1], [0]*32768]:
            with self.assertRaises(ValueError):
                next(generate(None, ids, request=0, steps=1, seed=0, ring=None))
        with self.assertRaises(ValueError):
            next(generate(None, [0], request=0, steps=1, seed=0, ring=None, edit=lambda k, h: h))


if __name__ == "__main__":
    unittest.main()
