"""Run with TREPANNINK_TEST_CUDA=1 after make -C native/sampler."""
import os
import unittest

import numpy as np

from trepannink.engine import VOCAB
from trepannink.gpu_sampling import GpuSampler
from trepannink.native import select
from trepannink.sampling import Settings


class Validation(unittest.TestCase):
    def test_invalid(self):
        sampler = object.__new__(GpuSampler)
        for scores in ([], [np.inf], [-np.inf], [np.nan], [[1]]):
            with self.assertRaises(ValueError):
                sampler(np.array(scores, np.float32), 0., Settings())
        for scores in (np.ones(VOCAB + 1, np.float32), np.ones(1, np.float64)):
            with self.assertRaises(ValueError):
                sampler(scores, 0., Settings())
        for u in (-1., 1., np.nan):
            with self.assertRaises(ValueError):
                sampler(np.ones(1, np.float32), u, Settings())


@unittest.skipUnless(os.getenv("TREPANNINK_TEST_CUDA") == "1", "opt-in CUDA tests")
class CudaSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = GpuSampler()
        cls.addClassCleanup(cls.sample.close)

    def test_ties_and_exact_boundaries(self):
        scores = np.array([0., -1., -0., -1., 0., -1., -0., -1.], np.float32)[::2]
        for u, token in [(0., 0), (.5, 1), (np.nextafter(1., 0.), 1)]:
            self.assertEqual(self.sample(scores, u, Settings(1., .5)), (token, 2))
        self.assertEqual(self.sample(scores, .9, Settings(0., 1.)), (0, 1))
        flat = np.zeros(VOCAB, np.float32)
        self.assertEqual(self.sample(flat, .5, Settings(1., 1.)), (VOCAB // 2, VOCAB))
        flat[-1] = 100.
        self.assertEqual(self.sample(flat, .5, Settings(.01, 1.)), (VOCAB-1, VOCAB))

    def test_replay(self):
        rng = np.random.default_rng(1700)
        for n in (1, 255, 256, 257, 4097, VOCAB):
            scores = rng.normal(size=n).astype(np.float32)
            scores.flags.writeable = False
            before = scores.copy()
            for temp, p in ((.01, .95), (.65, .95), (1., 1.), (20., .3)):
                settings = Settings(temp, p)
                for u in rng.random(4):
                    expected = select(scores, u, settings)
                    for _ in range(3):
                        self.assertEqual(self.sample(scores, u, settings), expected)
            np.testing.assert_array_equal(scores, before)

    def test_close(self):
        with GpuSampler() as sampler:
            sampler(np.ones(1, np.float32), .1, Settings())
        sampler.close()
        with self.assertRaises(RuntimeError):
            sampler(np.ones(1, np.float32), .1, Settings())

    def test_small_nucleus(self):
        with GpuSampler(small_nucleus=True) as small:
            def compare(scores, u=.75, temp=.65, p=.95):
                args = np.asarray(scores, np.float32), u, Settings(temp, p)
                self.assertEqual(small(*args), self.sample(*args))

            compare([0., -0., -30.])
            compare([0., -1., 100.])
            compare([0.]*64)
            self.assertEqual(small.hits, 3)
            compare([0.]*65)                              # overflow
            compare([0., 0.], p=.5)                      # exact nucleus boundary
            compare([0., 0.], u=.5)                      # exact sample boundary
            compare([0., 0.], u=.5-1.e-10)               # close to a boundary
            compare([0., -1.], p=1.)
            compare([0.] + [-8.]*1000, temp=1.)          # excluded tail determines support
            self.assertEqual(small.hits, 3)
            rng = np.random.default_rng(761)
            for n in (1, 31, 64, 65, 255, 256, 257, 4096, VOCAB):
                for temp in (.01, .65, 5.):
                    for p in (.5, .95, 1.):
                        scores = rng.integers(-40, 11, size=n).astype(np.float32)
                        scores[0] = 12.
                        for u in (0., rng.random(), np.nextafter(1., 0.)):
                            compare(scores, u, temp, p)
