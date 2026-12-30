"""Synthetic checks of the compact decode measurements, independent of CUDA."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires numpy for the private capture analysis")
class CompactProbeTest(unittest.TestCase):
    def test_shared_expert_ids_in_different_banks(self):
        from bench.roof.four_compact import routes

        ids = np.tile(np.arange(8, dtype=np.int32), (2, 48, 4, 1))
        # On the second step the lanes select disjoint sets. Successive
        # passes share half the 32 experts in each bank.
        ids[1] += 8*np.arange(4, dtype=np.int32)[None, :, None]
        ids[1, 18:30] += 16
        ids[1, 30:42] += 32
        stats = routes(ids)
        self.assertEqual(stats["per_step_visits"], (8+32)*36/2)
        self.assertEqual(stats["per_step_distinct"], (8+64)*12/2)
        self.assertEqual(stats["min_intervening_expert_bytes"], 11*8*stats["bytes_per_expert"])
        self.assertEqual(stats["per_step_repeat_bytes"], 288*stats["bytes_per_expert"])

    def test_exponent_boundary_and_successive_passes(self):
        from bench.roof.four_compact import cache

        def sample(lane, visit, n):
            x = np.zeros((2, n, 8, 128), np.uint16)
            x[0, :, 1, 0] = 15 << 7
            x[0, :, 2, 0] = 16 << 7
            x[0, :, 3, :] = 255 << 7
            # A sign change in just one value head on the middle pass.
            if 18 <= visit < 30:
                x[1, :, 0, 0] = 0x8000
            return x

        stats = cache([1], sample)
        for name, count in (("full", 8), ("sliding", 40)):
            for kind, packed, equal in (("keys", 6, 8), ("values", 8, 7)):
                self.assertEqual(stats[name][kind], dict(heads=8*count, packable=packed*count,
                                                        compared=4*count, identical=equal*count//2))
