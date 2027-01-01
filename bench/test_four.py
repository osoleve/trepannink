import json
from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

from bench.four_boundaries import fresh, segments
from bench.last_note import digest, main
from bench.report_four import (cache_by_branch, compare, compare_builds, compare_live, extra_hits,
                               live_digest, read_run, timing)


RESULTS = Path(__file__).with_name("results")


class FourClients(unittest.TestCase):
    def test_feedback_replays(self):
        data = json.loads((RESULTS/"four-feedback.json").read_bytes())
        meta, rows, _ = read_run(RESULTS/"four-nucleus.jsonl")
        self.assertEqual(data["identical_bytes"], meta["generated"]*814060)
        receipts = digest([(r["case"], r["call"], r["receipt"]["cached"], r["receipt"]["output"],
                            r["receipt"]["sha256"]) for r in rows])
        for name in ("control", "verified", "device", "feedback"):
            run = data[name]
            summary, t = run["summary"], run["timing"]
            self.assertEqual(run["receipts_sha256"], receipts)
            for key in ("fixture", "calls", "generated", "cached", "prompt"):
                self.assertEqual(summary[key], meta[key])
            self.assertEqual(run["audit"]["resampled"], meta["generated"])
            self.assertEqual(run["audit"]["verified_bytes"], data["identical_bytes"])
            self.assertAlmostEqual(summary["seconds"], t["prefill_seconds"]+t["other_seconds"]
                                   +sum(t["seconds_by_width"]))
            self.assertEqual(sum(n*w for w, n in enumerate(t["steps_by_width"], 1)), meta["generated"])
            if name != "control":
                same = run["vs_control"]["same_prefix_length"]
                for key in ("same_trace", "same_output", "requests"):
                    self.assertEqual(same[key], meta["calls"])
        counts = data["feedback"]["timing"]["feedback_including_warmup"]
        self.assertGreater(counts["committed"], 0)
        self.assertEqual(counts["committed"]+counts["cancelled"], counts["launched"])
        study = data["paired"]
        for key, field in (("fixture", "fixture"), ("decoder", "build"), ("sampler", "sampler")):
            self.assertEqual(study[key], data["feedback"]["summary"][field])
        modes = {"original", "verified", "device", "feedback"}
        for row in study["windows"]:
            self.assertEqual(set(row["order"]), modes)
            self.assertEqual(set(row["elapsed_ns"]), modes)
            self.assertGreater(min(row["elapsed_ns"].values()), 0)
        for k in range(4):
            positions = [row["order"][k] for row in study["windows"]]
            self.assertEqual([positions.count(mode) for mode in modes], [3]*4)

    def test_nucleus_replay(self):
        from bench.roof.nucleus_report import summary
        report = summary()
        self.assertEqual(report["saved_fixed"]["avoided"], 31321)
        self.assertEqual(report["saved_live"]["avoided"], 12405)
        self.assertEqual(report["vs_previous"]["same_prefix_length"]["same_trace"], 156)
        self.assertAlmostEqual(report["vs_vllm"]["saved_seconds"], 2.158908, places=5)
        self.assertGreater(report["old_worker_new_other_s"], 436.46)
        self.assertAlmostEqual(report["reweighted_ms"], report["clocks"]["nucleus"]["full_ms"], places=2)

    def test_local_live_formatter_without_reference_service(self):
        from bench.token_stream import digest
        # The optional simulator lives outside this repository.
        spec = spec_from_file_location("local_live", Path(__file__).with_name("live_last_note.py"))
        sim = module_from_spec(spec)
        simulator = Mock()
        with patch.dict(sys.modules, lastnote=simulator):
            spec.loader.exec_module(sim)

        def run(case, model, ask, seed, **limits):
            ask([case], [], seed)
            return dict(id=case, initial=dict(steps=[], status="reply"), branches={})

        simulator.engine.run_case.side_effect = run
        simulator.bridge.parse.return_value = {}
        sim.tokenize = sim.counters = Mock(side_effect=AssertionError("contacted reference server"))
        ids = [3, 200010]
        plan = [dict(first=ids, key=str(i), case=str(i)) for i in range(4)]
        local = Mock(return_value=ids)
        sim.request = Mock(return_value=dict(usage=dict(prompt_tokens=2, completion_tokens=1),
                           choices=[dict(token_ids=[7], text="x", finish_reason="stop")],
                           receipt=dict(output=digest([7]), cached=0)))
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, "requires a candidate"):
                sim.live(plan, 0, folder, "vllm", local=local)
            sim.live(plan, 0, folder, "candidate", local=local, partial_tiles=True,
                     linear_continuations=True, small_sampler="abc")
            with (folder/"summary.jsonl").open() as f:
                meta = json.loads(next(f))
            self.assertTrue(meta["standalone"] and meta["partial_tiles"])
            self.assertTrue(meta["linear_continuations"])
            self.assertTrue(meta["small_nucleus"])
            self.assertEqual(meta["sampler"], "abc")
            self.assertEqual((local.call_count, meta["generated"], meta["calls"]), (4, 4, 4))
            sim.counters.assert_not_called()

    def test_fresh_replay_of_consumed_reply_and_sibling_prompt(self):
        calls = [dict(ids=x) for x in ([1, 2, 3], [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7, 8],
                                       [1, 2, 3, 4, 5, 9, 10])]
        rows = [dict(case=0, call=i, prompt=len(calls[i]["ids"]), generated=2,
                     receipt=dict(cached=n)) for i, n in enumerate((0, 4, 5, 5))]
        parts = segments(rows, rows[3], calls)
        self.assertEqual(parts, [("prefill", 0, 2), ("decode", 2, 4),
                                 ("prefill", 4, 5), ("prefill", 5, 6)])
        decoder = Mock()
        decoder.step.return_value = (9, b"scores", None)
        self.assertEqual(fresh(decoder, calls[3]["ids"], parts), b"scores")
        self.assertEqual(decoder.mock_calls, [
            call.reset(), call._prefill([1, 2]), call.step(3, predict=False),
            call.step(4, predict=False), call._prefill([5]), call._prefill([9]), call.step(10)])
        calls[3]["ids"][0] = 100
        with self.assertRaisesRegex(ValueError, "ambiguous prefix history"):
            segments(rows, rows[3], calls)

    def test_storage_switch(self):
        with TemporaryDirectory() as tmp:
            fixture = Path(tmp)/"fixture.json"
            fixture.write_text("[]")
            for flags in ([], ["--tiled-experts"], ["--no-fork-cache"], ["--direct-trace"],
                          ["--partial-tiles", "--linear-continuations"],
                          ["--compact-decode"], ["--partial-tiles"], ["--small-nucleus"],
                          ["--ink-8859-1"], ["--partial-tiles", "--compact-decode", "--direct-trace"]):
                argv = ["replay", str(fixture), "out", "--candidate", "model", *flags]
                with patch.object(sys, "argv", argv), patch("bench.four_server.run") as run, \
                        patch("bench.last_note.os.umask"):
                    main()
                    run.assert_called_once_with([], Path("model"), Path("out"),
                                                row_major="--tiled-experts" not in flags,
                                                fork_cache="--no-fork-cache" not in flags,
                                                direct="--direct-trace" in flags,
                                                compact="--compact-decode" in flags,
                                                partial_tiles="--partial-tiles" in flags,
                                                linear_continuations="--linear-continuations" in flags,
                                                small_nucleus="--small-nucleus" in flags,
                                                ink_8859_1="--ink-8859-1" in flags)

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
        for name in ("four-live-rows.jsonl", "four-fork-live.jsonl", "four-projection-live.jsonl",
                     "four-attention-live.jsonl"):
            report = compare_live(RESULTS/"four-live-vllm.jsonl", RESULTS/name)
            for arm in report.values():
                self.assertGreater(arm["tools"], 0)
                self.assertGreater(arm["generated"], 0)
                self.assertEqual((arm["replies"], arm["errors"]), (16, 0))

    def test_live_digest_excludes_scheduling(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            inputs = []
            for i in range(4):
                row = dict(key=str(i), calls=1, generated=1, prompt=2, tools=0, cached=0, start=0,
                           end=10**9)
                inputs.append(row)
                log = dict(ids=[i, 2], seed=i, tokens=[42],
                           receipt=dict(request=i, cached=0, sha256="a"*64))
                case = dict(row=dict(id=str(i)), logs=[log])
                (path/f"{i}.json").write_text(json.dumps(case))
            meta = dict(arm="candidate", calls=4, prompt=8, generated=4, tools=0, cached=0, seconds=1,
                        tokens_s=4, fixture="test")
            (path/"summary.jsonl").write_text("\n".join(map(json.dumps, [meta, *inputs])))
            expected = live_digest(path)
            log["receipt"]["request"] = 100
            (path/"3.json").write_text(json.dumps(case))
            self.assertEqual(live_digest(path), expected)
            log["receipt"]["sha256"] = "b"*64
            (path/"3.json").write_text(json.dumps(case))
            self.assertNotEqual(live_digest(path), expected)

    def test_reused_parent(self):
        run = RESULTS/"four-fork.jsonl"
        self.assertGreater(compare(RESULTS/"four-vllm.jsonl", run)["speedup"], 0)
        report = compare_builds(RESULTS/"four-rows.jsonl", run)
        self.assertEqual(report["extra_hits"], 54708)
        self.assertEqual(report["same_prefix_length"],
                         dict(requests=134, generated=27144, same_trace=134, same_output=134))
        self.assertEqual(report["changed_prefix_length"],
                         dict(requests=22, generated=4178, same_trace=0, same_output=1))
        probe = json.loads((RESULTS/"four-fork-boundaries.json").read_bytes())
        self.assertEqual(probe["fixture"], read_run(run)[0]["fixture"])
        self.assertEqual(probe["pairs"], report["changed_prefix_length"]["requests"])
        self.assertEqual(probe["matched_first_payloads"], 2*probe["pairs"])
        self.assertEqual(probe["different_first_payloads"], probe["pairs"])
        self.assertEqual(probe["bytes_per_payload"], 814056)

    def test_recorded_worker_totals(self):
        for label in ("four", "four-live", "four-fork", "four-fork-live",
                      "four-projection", "four-projection-live", "four-attention", "four-attention-live"):
            suffix = "-rows.jsonl" if label in ("four", "four-live") else ".jsonl"
            run = RESULTS/(label+suffix)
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

    def test_linear_replay_totals(self):
        report = json.loads((RESULTS/"four-linear.json").read_bytes())
        for mode in ("control", "linear"):
            run = report[mode]
            meta, timing, audit = run["summary"], run["timing"], run["audit"]
            self.assertEqual(meta.get("linear_continuations", False), mode == "linear")
            self.assertEqual(audit["fixture"], meta["fixture"])
            self.assertEqual(audit["resampled"], meta["generated"])
            self.assertEqual(audit["verified_bytes"], meta["generated"]*814060)
            self.assertEqual(timing["prefilled"]+meta["cached"]+meta["calls"], meta["prompt"])
            self.assertAlmostEqual(sum(timing["seconds_by_width"])+timing["prefill_seconds"]
                                   +timing["other_seconds"], meta["seconds"])
            groups = run["prefill_groups"].values()
            self.assertEqual(sum(g["calls"] for g in groups), meta["calls"])
            self.assertEqual(sum(g["rows"] for g in groups), timing["prefilled"])
            self.assertAlmostEqual(sum(g["seconds"] for g in groups), timing["prefill_seconds"])
            widths = timing["scheduler"]["prefill_rounds_by_width"]
            self.assertEqual(sum(i*n for i, n in enumerate(widths, 1)), meta["calls"])
        same = report["comparison"]["same_prefix_length"]
        drift = report["drift"]
        self.assertEqual(same["requests"], drift["calls"])
        self.assertEqual(same["requests"]-same["same_output"], drift["divergence"]["requests"])
        for key in ("requests", "same_trace", "same_output"):
            self.assertEqual(sum(g[key] for g in drift["by_prefix_history"].values()), same[key])
        routes = json.loads((RESULTS/"four-fork-routes.json").read_bytes())
        profile = report["stage_profile"]
        self.assertEqual(profile["payload_sha256"], routes["results"]["recorded"]["payload_sha256"])
        self.assertEqual(sum(w["steps"] for w in profile["windows"]), 300)
        for window in profile["windows"]:
            self.assertTrue(0 < sum(window["stage_ns"].values()) <= window["lane_ns"])

    def test_shared_decode_replay(self):
        data = json.loads((RESULTS/"four-shared.json").read_bytes())
        reference = read_run(RESULTS/"four-nucleus.jsonl")[0]
        for arm in ("control", "candidate"):
            run = data[arm]
            meta, clocks = run["summary"], run["timing"]
            self.assertEqual(meta["fixture"], reference["fixture"])
            self.assertFalse(meta.get("linear_continuations"))
            self.assertEqual(run["audit"]["resampled"], reference["generated"])
            self.assertEqual(run["audit"]["verified_bytes"], data["identical_bytes"])
            self.assertAlmostEqual(sum(clocks["seconds_by_width"])+clocks["prefill_seconds"]
                                   +clocks["other_seconds"], meta["seconds"])
        self.assertEqual(data["identical_bytes"], reference["generated"]*814060)
        self.assertEqual(sum(data["decisions_by_width"]), reference["generated"])
        self.assertEqual(data["control"]["summary"]["sampler"], data["candidate"]["summary"]["sampler"])
        for comparison in ("comparison", "control_vs_archived"):
            same = data[comparison]["same_prefix_length"]
            for key in ("same_trace", "same_output", "requests"):
                self.assertEqual(same[key], reference["calls"])

    def test_shared_decode_stages(self):
        fixture = read_run(RESULTS/"four-nucleus.jsonl")[0]["fixture"]
        studies = {}
        for line in (RESULTS/"four-shared-stages.jsonl").read_text().splitlines():
            row = json.loads(line)
            key = row["study"]
            if "comparison" not in row:
                self.assertNotIn(key, studies)
                self.assertEqual(row["fixture"], fixture)
                self.assertGreater(row["steps_per_block"], row["warmup_steps"])
                studies[key] = row
                continue
            pairs = row["paired_delta_us"]
            self.assertEqual(len(pairs), studies[key]["blocks"])
            self.assertEqual(sum(x < 0 for x in pairs), row["faster_blocks"])
            self.assertAlmostEqual(median(pairs), row["median_delta_us"], delta=.006)
        self.assertEqual(len(studies), 8)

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
            self.assertNotIn("scheduler", result)
            feedback = path/"captures/feedback.json"
            counts = dict(launched=2, committed=1, cancelled=1)
            feedback.write_text(json.dumps(counts))
            self.assertEqual(timing(path)["feedback_including_warmup"], counts)
            feedback.write_text(json.dumps(dict(counts, committed=0)))
            with self.assertRaisesRegex(ValueError, "unresolved"):
                timing(path)
            feedback.unlink()
            log = path/"captures/rounds.json"
            full = [[], [], list(enumerate(range(1, 5)))]
            rounds = [[[], [0], []], full, full, full, [[0], [1], []], full,
                      [[1, 2], [], [[0, 1]]]]
            log.write_text(json.dumps(rounds))
            self.assertEqual(timing(path)["scheduler"], dict(
                rounds=3, reader_blocked_rounds=2, reader_blocked_steps=1,
                reader_blocked_lane_steps=2, prefill_rounds_by_width=[1, 0, 0, 0],
                max_decode_gap_ms=5e-6))
            for bad in (rounds[:-1], rounds[:-1]+[[[0], [], [[0, 1]]]],
                        rounds[:-1]+[full], rounds[1:]):
                log.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    timing(path)
            log.unlink()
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
