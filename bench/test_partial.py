"""Host-only checks for the public four-client measurements."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from bench.roof import partial_report, prompt_delta
from bench.roof.four_context import bins


class PromptMeasurements(unittest.TestCase):
    def test_context_bounds(self):
        # Four prompts of 1024 tokens each. With two tokens generated on
        # each lane the first and second steps fall in adjacent bins.
        rows = [dict(start=0, end=20, prompt=1024, generated=2) for _ in range(4)]
        ticks = [("step", 4, 70, 80), ("step", 4, 80, 90)]
        self.assertEqual(bins(rows, ticks)["bins"],
                         {k: dict(steps=1, ns=10) for k in ("1024", "2048")})
        # One unknown narrower step could already have crossed the boundary.
        rows[0]["generated"] += 1
        self.assertEqual(bins(rows, ticks)["bins"]["uncertain"]["steps"], 1)
        # A client starting too late to guarantee overlap is excluded.
        rows[1]["start"] = 2
        self.assertEqual(bins(rows, ticks)["bins"]["uncertain"]["steps"], 2)

    def test_first_distribution(self):
        p = prompt_delta.probabilities(np.array([10000., 10000., -10000.], dtype=np.float32))
        np.testing.assert_array_equal(p, [.5, .5, 0.])
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            prompt_delta.probabilities(np.array([1., np.nan]))

    def test_first_requires_matched_sampling(self):
        meta = dict(fixture="fixture", arm="candidate", build="cuda")
        row = dict(case=0, call=0, prompt=2, branch="initial", generated=1, receipt=dict(cached=0))
        p, q = np.array([.4, .6]), np.array([.7, .3])
        with patch.object(prompt_delta, "read_run", return_value=(meta, [row], 1)), \
                patch.object(prompt_delta, "decisions") as decisions, \
                patch.object(prompt_delta, "scores", side_effect=[p, q]):
            decisions.side_effect = [[("a", 1)], [("b", 0)]]
            with self.assertRaisesRegex(ValueError, "different conditioning"):
                prompt_delta.report(Path("a"), Path("b"))
            decisions.side_effect = [[("a", 1)], [("a", 0)]]
            data = prompt_delta.report(Path("a"), Path("b"))
            self.assertEqual((data["same_top"], data["same_draw"]), (0, 0))
            self.assertAlmostEqual(data["total_variation"]["mean"], .3)
            self.assertEqual(data["divergence"]["shared_tokens"]["median"], 0)

    def test_reports_and_incomplete_timings(self):
        self.assertEqual(set(partial_report.scalar()), {"control", "bounded"})
        self.assertEqual(partial_report.rewind(), {"control": 1712, "bounded": 1671})
        for key in ("standalone", "partial", "bounded"):
            report = partial_report.summarize(key)
            self.assertEqual(report["fixed"]["requests"]+report["fixed"]["changed_cache"]["requests"], 156)
            self.assertEqual(report["fixed"]["tails"], 150)
        name = "four-standalone"
        with (partial_report.ROOT/(name+".jsonl")).open() as f:
            meta = json.loads(next(f))
        audit = partial_report.get(name+"-audit")
        timing = partial_report.get(name+"-timing")
        with self.assertRaisesRegex(ValueError, "incomplete audit"):
            partial_report.timing(meta, timing, dict(audit, resampled=0))
        timing["steps_by_width"][-1] -= 1
        with self.assertRaisesRegex(ValueError, "worker times"):
            partial_report.timing(meta, timing, audit)

    def test_common_draw(self):
        r = partial_report.get("four-bounded-example")
        self.assertTrue(r["same_top_two"])
        self.assertEqual(r["retained"], 2)
        self.assertEqual(r["ranks"], [2, 1])
        self.assertEqual(r["ranks"], [1+int(r["uniform"] >= p) for p in r["first_mass"]])
