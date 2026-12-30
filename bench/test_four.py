import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bench.last_note import main
from bench.report_four import cache_by_branch, compare, compare_live, extra_hits, read_run, timing


RESULTS = Path(__file__).with_name("results")


class FourClients(unittest.TestCase):
    def test_storage_switch(self):
        with TemporaryDirectory() as tmp:
            fixture = Path(tmp)/"fixture.json"
            fixture.write_text("[]")
            for flags in ([], ["--tiled-experts"]):
                argv = ["replay", str(fixture), "out", "--candidate", "model", *flags]
                with patch.object(sys, "argv", argv), patch("bench.four_server.run") as run, \
                        patch("bench.last_note.os.umask"):
                    main()
                    run.assert_called_once_with([], Path("model"), Path("out"), row_major=not flags)

    def test_replay(self):
        baseline = RESULTS/"four-vllm.jsonl"
        traces = []
        for name in ("four-tiled", "four-rows"):
            path = RESULTS/(name+".jsonl")
            meta, rows, _ = read_run(path)
            self.assertEqual((meta["cases"], len(rows), meta["generated"]), (12, 156, 31322))
            result = compare(baseline, path)
            self.assertGreater(result["four_active_fraction"]["candidate"], .5)
            self.assertGreater(result["speedup"], 0)
            self.assertEqual(sum(b["calls"] for b in cache_by_branch(path).values()), len(rows))
            traces.append([(r["receipt"]["sha256"], r["receipt"]["output"]) for r in rows])
        self.assertEqual(*traces)

    def test_changed_branch_or_missing_receipt_fails(self):
        baseline = RESULTS/"four-vllm.jsonl"
        meta, rows, _ = read_run(RESULTS/"four-tiled.jsonl")
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"run"
            branch = rows[1]["branch"]
            rows[1]["branch"] = "other"
            p.write_text("\n".join(map(json.dumps, [meta, *rows])))
            with self.assertRaisesRegex(ValueError, "different workloads"):
                compare(baseline, p)
            rows[1]["branch"] = branch
            rows[1]["receipt"]["records"] -= 1
            p.write_text("\n".join(map(json.dumps, [meta, *rows])))
            with self.assertRaisesRegex(ValueError, "bad receipt"):
                compare(baseline, p)

    def test_live_runs(self):
        report = compare_live(RESULTS/"four-live-vllm.jsonl", RESULTS/"four-live-rows.jsonl")
        for arm in report.values():
            self.assertGreater(arm["tools"], 0)
            self.assertGreater(arm["generated"], 0)
            self.assertEqual((arm["replies"], arm["errors"]), (16, 0))

    def test_recorded_worker_totals(self):
        for label in ("four", "four-live"):
            run = RESULTS/(label+"-rows.jsonl")
            with run.open() as f:
                meta = json.loads(next(f))
            t = json.loads((RESULTS/(label+"-timing.json")).read_bytes())
            self.assertEqual(meta["fixture"], t["fixture"])
            audit = json.loads((RESULTS/(label+"-audit.json")).read_bytes())
            self.assertEqual((audit["fixture"], audit["requests"], audit["resampled"]),
                             (meta["fixture"], meta["calls"], meta["generated"]))
            self.assertEqual(audit["verified_bytes"], meta["generated"]*814060)
            self.assertEqual(t["prefilled"]+meta["calls"]+meta["cached"], meta["prompt"])
            self.assertEqual(sum(i*n for i, n in enumerate(t["steps_by_width"], 1)), meta["generated"])
            self.assertAlmostEqual(sum(t["seconds_by_width"])+t["prefill_seconds"]+t["other_seconds"],
                                   meta["seconds"])
            for field in ("calls", "prompt", "cached"):
                self.assertEqual(sum(b[field] for b in t["branches"].values()), meta[field])

    def test_worker_intervals(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"captures").mkdir()
            (path/"summary.jsonl").write_text(json.dumps(
                dict(arm="candidate", fixture="local", prompt=40, cached=10, calls=4,
                     generated=5, seconds=1)))
            ticks = path/"captures/ticks.json"
            events = [["prefill", 40, 1, 9], ["step", 4, 9, 10], ["step", 4, 10, 11],
                      ["step", 4, 11, 12], ["prefill", 26, 19, 30], ["step", 4, 30, 35],
                      ["step", 1, 38, 40]]
            ticks.write_text(json.dumps(events))
            result = timing(path)
            self.assertEqual(result["steps_by_width"], [1, 0, 0, 1])
            self.assertEqual(result["prefilled"], 26)
            self.assertAlmostEqual(result["other_seconds"], 1-18e-9, places=12)
            for broken in (events[:-1], events + [events[-1]], events[:4]+events[5:]):
                ticks.write_text(json.dumps(broken))
                with self.assertRaises(ValueError):
                    timing(path)

    def test_fork_estimate_requires_exact_hit_and_incremental_gain(self):
        def sample(ids, cached):
            return dict(ids=ids, receipt=dict(cached=cached))
        logs = [sample([4, 3, 2, 1], 0), sample([4, 3, 2, 9], 1),
                sample([4, 6, 2, 8], 0), sample([4, 3, 2, 9, 1], 4)]
        self.assertEqual(extra_hits([(1, logs)]), dict(additional_requests=1, additional_tokens=2))
