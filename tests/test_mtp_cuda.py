"""Optional CUDA release comparison. No target decoder or model responses."""
import os
import unittest

import numpy as np

from trepannink.engine import WIDTH
from trepannink.mtp import Proposer
from trepannink.mtp_cuda import GpuProposer, MAX_CONTEXT, _bits


class DraftCudaTest(unittest.TestCase):
    def test_shape_and_finiteness(self):
        proposer = object.__new__(GpuProposer)
        row = np.zeros((1, 4, WIDTH), np.uint16)
        for taps in (row[:, :3], row[:0], row.astype(np.float64),
                     np.broadcast_to(row, (MAX_CONTEXT+1, 4, WIDTH)),
                     np.full_like(row, 0x7f80)):
            with self.assertRaises(ValueError):
                proposer.propose(taps, 0)
        with self.assertRaises(ValueError):
            proposer.propose(row, -1)

    @unittest.skipUnless(os.getenv("TREPANNINK_MTP_MODEL")
                         and os.getenv("TREPANNINK_TEST_CUDA") == "1",
                         "opt-in release CUDA draft test")
    def test_release_comparison(self):
        model = Proposer(os.environ["TREPANNINK_MTP_MODEL"])
        with GpuProposer(model) as gpu:
            for n in (5, 64, 257, 1025):
                with self.subTest(n=n):
                    taps = np.random.default_rng(135).standard_normal((n, 4, WIDTH)).astype(np.float32)
                    expected, cpu = model.propose(taps, 42)
                    ids, cuda = gpu.propose(taps, 42)
                    self.assertTrue(np.array_equal(cuda, gpu.propose(_bits(taps), 42)[1]))
                    self.assertLessEqual(np.abs(cuda).max(), 30.)
                    self.assertEqual(ids.tolist(), cuda.argmax(axis=1).tolist())
                    different = np.flatnonzero(ids != expected)
                    count = int(different[0]) if different.size else 7
                    self.assertGreaterEqual(count, 5)
                    # After a mismatch the Markov inputs differ.
                    end = min(count+1, 7)
                    delta = cuda[:end] - cpu[:end]
                    self.assertLess(np.linalg.norm(delta) / np.linalg.norm(cpu[:end]), .01)
        gpu.close()
        with self.assertRaises(RuntimeError):
            gpu.propose(taps, 42)
