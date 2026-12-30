import unittest

import numpy as np

from bench.expert_traffic import traffic
from bench.route_windows import analyse, dispatch, overlaps


def shared(n):
    return np.broadcast_to(np.arange(8, dtype=np.uint8), (n, 48, 8)).copy()


class RouteWindowsTests(unittest.TestCase):
    def test_exit_and_token_alignment(self):
        ids = shared(2)
        ids[:, 18:30] = ids[:, 18:30, ::-1].copy()
        ids[:, 29] += 4
        ids[:, 41] += 8
        ids[1] += 16
        result = overlaps(ids)
        for key, exit_mean in (("1-2", 4), ("2-3", 4), ("1-3", 0)):
            self.assertEqual(result[key]["retained"], [16]*11 + [2*exit_mean])
            self.assertEqual(result[key]["mean_L6_16"], 8)
            self.assertEqual(result[key]["mean_L17"], exit_mean)

    def test_short_block_matches_existing_traffic(self):
        ids = shared(14)
        ids[2:7, 44:] += 8
        expected = traffic(ids)
        actual = dispatch(ids, 32)
        for width in ("4", "8", "32"):
            for field in ("groups", "bytes"):
                self.assertEqual(actual[width][field], expected[width][field])
        self.assertEqual(actual["ideal"], expected["32"])

    def test_skewed_exit_load(self):
        ids = shared(3)
        ids[0, 41] += 8
        result = analyse(ids)["pass_loads"]
        self.assertEqual(result["1"]["L17"]["effective"], 8)
        self.assertEqual(result["3"]["L6_16"]["slots"], 3*11*8)
        self.assertEqual(result["3"]["L17"]["occupied"], 16)
        self.assertAlmostEqual(result["3"]["L17"]["effective"], 24**2/(8*5))

    def test_partial_window_and_padding(self):
        ids = shared(33)
        report = dispatch(ids, 32)
        self.assertEqual(report["windows"], 2)
        self.assertEqual(report["slots"], 33*48*8)
        self.assertEqual(report["ideal"]["groups"], 2*48*8)
        self.assertEqual(report["16"]["groups"], 3*48*8)
        self.assertAlmostEqual(report["16"]["padded_over_actual"], 48/33)
        self.assertEqual(report["singletons"], 48*8)
        self.assertEqual(report["effective"], 8)
        self.assertEqual(dispatch(ids, 64)["ideal"]["groups"], 48*8)

    def test_invalid(self):
        for bad in (shared(0), shared(1)[:, :47], shared(1).astype(float),
                    shared(1)+121, shared(1)*0):
            with self.assertRaises(ValueError):
                analyse(bad)
