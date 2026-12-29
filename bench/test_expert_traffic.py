import unittest

import numpy as np

from bench.cold_sweep import prefixes
from bench.expert_traffic import traffic
from bench.matched import short_counts


class ExpertTrafficTests(unittest.TestCase):
    def test_shared(self):
        routes = np.broadcast_to(np.arange(8), (5, 48, 8))
        sizes = 44*4478976 + 4*8211456
        report = traffic(routes)
        self.assertEqual(report["split_buckets"], 8*48)
        for width, groups in ((1, 5), (4, 2), (8, 1), (32, 1)):
            self.assertEqual(report[str(width)], dict(groups=8*48*groups, bytes=8*groups*sizes))

    def test_disjoint(self):
        routes = np.broadcast_to(np.arange(128).reshape(16, 1, 8), (16, 48, 8))
        report = traffic(routes)
        self.assertEqual(report["split_buckets"], 0)
        self.assertEqual(report["1"], report["32"])
        self.assertEqual(report["4"]["groups"], 128*48)

    def test_invalid_selection(self):
        for bad in (np.zeros((1, 48, 8), dtype=int), np.broadcast_to(np.arange(121, 129), (2, 48, 8)),
                    np.zeros((33, 48, 8), dtype=int), np.zeros((3, 24, 8), dtype=int)):
            with self.assertRaises(ValueError):
                traffic(bad)

    def test_short_counts_keep_generation_length(self):
        tasks = dict(count=(list(range(14)), list(range(14, 62))))
        extra = short_counts(tasks)
        self.assertEqual(set(extra), {"count-5", "count-8"})
        self.assertEqual(set(tasks), {"count"})
        for n in (5, 8):
            self.assertEqual(extra[f"count-{n}"], (list(range(n)), list(range(n, n+48))))

    def test_sweep_uses_prefixes_without_padding(self):
        tasks = dict(count=(list(range(14)), list(range(14, 62))), prose=(list(range(18)), []))
        prompts = list(prefixes(tasks))
        self.assertEqual(len(prompts), 24)
        self.assertEqual([len(ids) for k, ids in prompts if k == "prose"][-1], 18)
        self.assertIn(("count", list(range(32))), prompts)
        for _, ids in prompts:
            self.assertEqual(ids, list(range(len(ids))))
