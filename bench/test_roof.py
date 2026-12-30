from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench.matched import measure
from bench.roof.report import aggregate, decode_pairs, integrate, validate


class Roofline(unittest.TestCase):
    def test_integral_keeps_crossing_bins(self):
        bins = [(i, i+1_000_000, 2, 1) for i in range(0, 20_000_000, 1_000_000)]
        r = integrate(bins, 5_300_000, 9_700_000)
        self.assertEqual((r["bins"], r["read"], r["write"]), (10, 640, 320))
        for bad in [bins[6:], bins[:8], bins[:6]+bins[7:], bins[:6]+bins[5:]]:
            with self.assertRaises(ValueError):
                integrate(bad, 5_300_000, 9_700_000)

    def test_slow_visit_has_equal_weight(self):
        up = dict(op="up", repetitions=2, ms=10, layer=19, tokens=14, experts=16,
                  issued_rows=128, read=4096, write=1024)
        down = dict(up, op="down", repetitions=1, ms=7, layer=20)
        result = aggregate([up, down])
        self.assertEqual(result["ms"], 12)
        self.assertEqual(result["GBs"], 7680/12/1e6)
        self.assertEqual(result["FLOP_B"], 112*2*2304*(2304+1152)/7680)
        self.assertAlmostEqual(result["padding"], 128/112-1)
        self.assertAlmostEqual(result["weight_GB"], 16*2304*(2304*9/16+1152*33/32)/1e9)
        with self.assertRaises(ValueError):
            aggregate([dict(up, op="hot-up")])

    def test_validate_requires_all_pairs(self):
        layers = [*range(18), *range(6, 18), *range(6, 24)]
        rows = [dict(op=op, visit=i, layer=l, tokens=14, experts=16, jobs=20, issued_rows=112)
                for i, l in enumerate(layers) for op in ("up", "down")]
        validate(rows, 14)
        for bad in (rows[:-1], rows[::-1], [dict(rows[0], jobs=21)]+rows[1:]):
            with self.assertRaises(ValueError):
                validate(bad, 14)

    def test_decode_times_complete_graphs(self):
        rows = [dict(op=op, visit=48, tokens=1, issued_rows=384, ms=12, read=3000,
                     write=600, repetitions=n)
                for op, n in [("decode-up", 2), ("decode-down", 4)]]*5
        pair = decode_pairs(dict(decode=rows))[0]
        self.assertEqual(pair["ms"], 9)
        self.assertEqual(pair["GBs"], .0003)
        with self.assertRaises(ValueError):
            decode_pairs(dict(decode=rows[:-2]))

    def test_spacing_applies_to_both_arms_outside_requests(self):
        plan = dict(cases=[dict(id="count", prefix_tokens=0)])
        for spaced in (True, False):
            events = []

            def request(port, arm, *args):
                events.append(arm)
                return dict(start_ns=1, done_ns=2)

            with patch("bench.matched.request", request), patch("bench.matched.sleep", events.append), \
                    patch("builtins.print"):
                measure(SimpleNamespace(repeats=2, spaced_count=spaced, port=1), None,
                        dict(count=([1], [2])), plan, 2, StringIO(), None)
            arms = ["vllm", "candidate", "vllm", "candidate", "candidate", "vllm"]
            self.assertEqual(events, [v for a in arms for v in (.25, a)] if spaced else arms)
