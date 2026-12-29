"""Synthetic CPU-only decision records."""
from dataclasses import replace
import json
import math
import unittest

import numpy as np

from trepannink.engine import Record, VOCAB, WIDTH
from trepannink.observe import compare, observe
from trepannink.sampling import Settings


def row(words=(0x3f80, 0xc000, 0), scores=(), token=0):
    passes = np.repeat(np.array(words, dtype="<u2"), WIDTH)
    logits = np.zeros(VOCAB, dtype="<f4")
    logits[:len(scores)] = scores
    return Record(7, 2, 8, "ab" * 32, Settings(1, 1), 5, .5, token,
                  passes.tobytes() + logits.tobytes(), VOCAB, "private-label")


class ObserveTest(unittest.TestCase):
    def test_frame(self):
        record = row(scores=[0, 1, 3, 2, 1, 1, 1], token=6)
        frame = observe(record)
        self.assertEqual(json.loads(json.dumps(frame, allow_nan=False)), frame)
        self.assertAlmostEqual(frame.pop("chosen_logprob"),
                               1 - math.log(VOCAB - 6 + 4*math.e + math.exp(2) + math.exp(3)))
        self.assertEqual(frame, dict(request=7, step=2, position=8, prefix_sha256="ab" * 32,
                                     token=6, top2_ids=[2, 3], margin=1., top5_ids=[2, 3, 1, 4, 5],
                                     chosen_rank=6, pass_rms=[1., 2., 0.],
                                     pair_relative_l2=[1.5, 1., 1.]))
        self.assertEqual(record, row(scores=[0, 1, 3, 2, 1, 1, 1], token=6))

    def test_all_tied_and_zero(self):
        frame = observe(row(words=(0, 0x8000, 0), token=VOCAB-1))
        self.assertEqual(frame["top5_ids"], list(range(5)))
        self.assertEqual(frame["margin"], 0)
        self.assertEqual(frame["chosen_rank"], VOCAB)
        self.assertAlmostEqual(frame["chosen_logprob"], -math.log(VOCAB))
        self.assertEqual(frame["pair_relative_l2"], [0, 0, 0])

    def test_extremes(self):
        limit = float(np.finfo(np.float32).max)
        with np.errstate(all="raise"):
            frame = observe(row((1, 0x7f7f, 0xff7f), [limit, -limit], 1))
        json.dumps(frame, allow_nan=False)
        self.assertEqual(frame["chosen_logprob"], -2 * limit)
        self.assertEqual(frame["pass_rms"][0], 2.0**-133)
        self.assertEqual(frame["pair_relative_l2"][2], 2)

    def test_invalid(self):
        a = row()
        for bad in (row(scores=[np.inf]), row(scores=[np.nan]), row(words=(0, 0xff80, 0)),
                    row(words=(0x7fc0, 0, 0)), row(token=-1), row(token=VOCAB),
                    replace(a, request=True), replace(a, step=-1), replace(a, position=1),
                    replace(a, prefix_sha256="private"), replace(a, payload=b"")):
            with self.assertRaises(ValueError):
                observe(bad)

    def test_forks(self):
        a = row()
        b = replace(row((0x3f80, 0xbf80, 0x4000), token=1), request=8, step=0)
        change = compare(a, b)
        self.assertEqual(json.loads(json.dumps(change, allow_nan=False)),
                         dict(shared_prefix=True, pass_relative_l2=[0, .5, 1]))
        self.assertEqual(compare(b, a), change)
        self.assertEqual(compare(a, a)["pass_relative_l2"], [0, 0, 0])
        for other in (replace(b, position=9), replace(b, prefix_sha256="cd" * 32)):
            self.assertEqual(compare(a, other), dict(shared_prefix=False, pass_relative_l2=None))
        with self.assertRaises(ValueError):
            compare(a, row(scores=[np.nan]))
