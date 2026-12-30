"""CPU checks for the value experiment. No model, CUDA or private fixtures."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bench.roof.value_report import ROOT, interval, plot, report, trials
from bench.roof.watch_run import number, summarize


class Values(unittest.TestCase):
    def test_public_pairs(self):
        summary, raw = report()
        self.assertAlmostEqual(summary["target_ms"], .665822, places=5)
        for case in ("long", "short"):
            for measure in ("lane_ns", "wall_ns"):
                parts = summary["saved_ms"][case+"_"+measure]
                self.assertLess(parts["alias"][1], 0)
                self.assertGreater(parts["alias"][2], 0)
                self.assertLess(parts["unroll"][2], 0)
                self.assertLess(parts["four"][2], 0)
        self.assertEqual(plot(raw, summary["target_ms"]),
                         (ROOT/"four-values.svg").read_text(encoding="utf-8"))

    def test_reject_drift(self):
        meta, *rows = map(json.loads, (ROOT/"four-values-pairs.jsonl").read_text().splitlines())
        with TemporaryDirectory() as folder:
            path = Path(folder)/"pairs.jsonl"
            for field, value in (("arm", "base"), ("steps", 1), ("advance", 0), ("trace", ["0"*64]*4)):
                altered = [meta, rows[0], dict(rows[1], **{field: value}), *rows[2:]]
                path.write_text("\n".join(map(json.dumps, altered)))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    trials(path, meta["fixture"], False)

    def test_order_statistics(self):
        self.assertEqual(interval(list(reversed(range(12)))), [5.5, 2, 9])
        with self.assertRaises(ValueError):
            interval([1]*11)

    def test_telemetry(self):
        self.assertIsNone(number("[N/A]"))
        self.assertEqual((number("Active"), number("Not Active")), (1, 0))
        rows = [dict(t=t*10**9, pswpin=2*t, MemAvailable=100-t) for t in range(5)]
        data = summarize(rows, 10**9, 3*10**9)
        self.assertEqual((data["samples"], data["pswpin"], data["max_gap_s"]), (3, 4, 1))
        self.assertEqual(data["MemAvailable"], [97, 98, 99])
        self.assertIsNone(data["clocks.current.memory"])
        with self.assertRaises(ValueError):
            summarize(rows[::-1], 0, 5*10**9)
