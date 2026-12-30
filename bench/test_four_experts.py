"""Verify the published comparisons off-device, including CUPTI coverage."""
import json
from copy import deepcopy
import unittest

from bench.roof.four_report import ARMS, RESULTS, points, summarize
from bench.report_four import compare_builds, read_run


class FourExperts(unittest.TestCase):
    def setUp(self):
        self.meta, *self.trials = map(json.loads, (RESULTS/"four-experts.jsonl").read_text().splitlines())

    def test_alternating_replay(self):
        recorded = json.loads((RESULTS/"four-fork-routes.json").read_bytes())
        self.assertEqual(self.meta["fixture"], recorded["fixture"])
        self.assertEqual(self.meta["steps"], list(range(5, recorded["steps"], 8)))
        self.assertEqual(len(self.trials), 12)
        data = points(self.meta, self.trials)
        result = summarize(data)
        self.assertEqual([len(data[k]) for k in ARMS], [6, 6])
        for before, after in zip(data[ARMS[0]], data[ARMS[1]]):
            self.assertLess(after["ms"], before["ms"])
            self.assertGreater(after["read_GBs"], before["read_GBs"])
        for arm, expected in zip(ARMS, (26.60, 24.93)):
            self.assertAlmostEqual(result[arm]["ms"], expected, places=2)
            for point in data[arm]:
                self.assertAlmostEqual(point["TFLOPs"]*1000/point["FLOP_B"],
                                       point["read_GBs"]+point["write_GBs"])
                self.assertGreater(point["read_GBs"]*point["ms"]*1e6,
                                   self.meta["weight_bytes_per_step"])

    def test_invalid_pairs(self):
        for row in (dict(counter_error="missed a sample"), dict(max_bin_ns=4_000_000),
                    dict(library=ARMS[1]), dict(read=123), dict(ms=[0]), dict(median_ms=0),
                    dict(sha256="wrong build")):
            trials = deepcopy(self.trials)
            trials[0].update(row)
            with self.assertRaises(ValueError):
                points(self.meta, trials)
        with self.assertRaises(ValueError):
            points(self.meta, self.trials[:-1])

    def test_four_projection_parity(self):
        run = RESULTS/"four-projection.jsonl"
        meta, _, _ = read_run(run)
        self.assertEqual(meta["fixture"], self.meta["fixture"])
        comparison = compare_builds(RESULTS/"four-fork.jsonl", run)
        self.assertEqual(comparison["same_prefix_length"],
                         dict(requests=156, generated=31322, same_trace=156, same_output=156))
        self.assertEqual(comparison["changed_prefix_length"]["requests"], 0)

    def test_whole_step_probe(self):
        routes = json.loads((RESULTS/"four-fork-routes.json").read_bytes())
        build = read_run(RESULTS/"four-projection.jsonl")[0]["build"]
        for name in ("four-projection", "four-grid", "four-stages"):
            probe = json.loads((RESULTS/(name+"-decode.json")).read_bytes())
            self.assertEqual(probe["build"] == build, name == "four-projection")
            self.assertEqual(probe["fixture"], routes["fixture"])
            self.assertEqual(probe["payload_sha256"], routes["results"]["recorded"]["payload_sha256"])
            self.assertEqual([(w["first"], w["steps"]) for w in probe["windows"]],
                             [(5, 100), (105, 100), (205, 100)])
            for w in probe["windows"]:
                self.assertNotIn("counter_error", w)
                self.assertTrue(0 < w["lane_ns"] <= w["elapsed_ns"])
                if name == "four-stages":
                    times = w["stage_ns"]
                    self.assertEqual(set(times), {"embedding", "pre", "attention", "mid",
                                                  "experts", "post", "final_with_head"})
                    self.assertGreater(min(times.values()), 0)
                    self.assertLess(sum(times.values()), w["lane_ns"])
                    continue
                self.assertTrue(0 < w["max_bin_ns"] <= 3_000_000)
                self.assertGreater(min(w["bins"], w["read"], w["write"]), 0)
                for key in ("read", "write"):
                    self.assertEqual(w[key] % 32, 0)

    def test_live_trace_comparison(self):
        check = json.loads((RESULTS/"four-projection-live-comparison.json").read_bytes())
        self.assertEqual(check["current"], check["previous"])
        for key, stem in (("previous", "four-fork"), ("current", "four-projection")):
            with (RESULTS/(stem+"-live.jsonl")).open() as f:
                meta = json.loads(next(f))
            for field in ("fixture", "calls", "generated"):
                self.assertEqual(check[key][field], meta[field])
