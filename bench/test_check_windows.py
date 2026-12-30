import unittest

import numpy as np

from bench.check_windows import compare, FORCED, ROW_BYTES, WIDTH


class WindowComparisonTests(unittest.TestCase):
    def test_matching_history_and_distinct_decisions(self):
        a = np.zeros((len(FORCED)+1, ROW_BYTES), np.uint8)
        self.assertTrue(compare(a, a)['exact'])
        b = a.copy()
        b[3, 6*WIDTH:].view('<f4')[14] = 15
        b[1, 2*WIDTH:].view('<u2')[0] = 0x3f80
        result = compare(a, b)
        self.assertFalse(result['exact'])
        self.assertEqual(result['changed_ids'], [3])
        self.assertEqual(result['first_tv'], 0)
        self.assertGreater(result['max_tv'], 0.5)
        self.assertGreater(result['max_loop_rel_l2'][1], 0)
        self.assertEqual(result['max_loop_rel_l2'][0], 0)

    def test_reject_invalid_or_partial_capture(self):
        a = np.zeros((len(FORCED)+1, ROW_BYTES), np.uint8)
        for bad in (a[:-1], a[:, :-1], a.view('i1')):
            with self.assertRaises(ValueError):
                compare(a, bad)
        for offset in (0, 6*WIDTH):
            b = a.copy()
            b[-1, offset:].view('<f4')[0] = np.nan
            with self.assertRaises(ValueError):
                compare(a, b)
