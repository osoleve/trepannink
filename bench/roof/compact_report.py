"""Validate the public summaries and print the bandwidth and timing comparisons."""
from pathlib import Path
import json
from math import isclose
from statistics import median

from bench.last_note import check
from bench.report_four import compare_builds, read_run, read_live
from trepannink.engine import ROW_BYTES

ROOT = Path(__file__).resolve().parents[1]/"results"


def load(name):
    return json.loads((ROOT/name).read_bytes())


def workload(suffix):
    previous, current = ("four-"+key+suffix for key in ("attention", "compact"))
    paths = [ROOT/(key+".jsonl") for key in (previous, current)]
    if suffix:
        hashes = load(current+"-comparison.json")
        check(hashes["previous"] == hashes["current"], "changed live cohort")
        before, after = (read_live(p)[0] for p in paths)
        digest = hashes["current"]
        check(all(digest[k] == before[k] == after[k] for k in ("fixture", "calls", "generated"))
              and len(bytes.fromhex(digest["sha256"])) == 32, "live digest totals")
    else:
        matches = compare_builds(*paths)["same_prefix_length"]
        before, after = (read_run(p)[0] for p in paths)
        check(matches["requests"] == matches["same_trace"] == matches["same_output"] == after["calls"],
              "changed replay")
    check(before["fixture"] == after["fixture"] and not before.get("compact_decode", False)
          and after["compact_decode"] and
          before["direct_trace"] and after["direct_trace"], "different runs")
    audit = load(current+"-audit.json")
    check(audit == dict(fixture=after["fixture"], requests=after["calls"], resampled=after["generated"],
                        verified_bytes=(ROW_BYTES+4)*after["generated"]), "incomplete audit")
    out = {}
    for key, meta in ((previous, before), (current, after)):
        ticks = load(key+"-timing.json")
        steps, sec = ticks["steps_by_width"], ticks["seconds_by_width"]
        check(ticks["fixture"] == meta["fixture"] and len(steps) == len(sec) == 4 and
              all(x > 0 for x in steps+sec) and sum(i*n for i, n in enumerate(steps, 1)) == meta["generated"]
              and isclose(sum(sec)+ticks["prefill_seconds"]+ticks["other_seconds"], meta["seconds"]),
              "inconsistent step totals")
        ms = 1000*sec[-1]/steps[-1]
        out[key] = dict(seconds=meta["seconds"], tokens_s=meta["tokens_s"], full_steps=steps[-1],
                        full_ms=ms, gap_ms=ms-43.75)
    return out


def traffic():
    a, b = (load("four-"+key+"-decode.json") for key in ("attention", "compact"))
    check(a["fixture"] == b["fixture"] and a["payload_sha256"] == b["payload_sha256"]
          and a["direct_trace"] and b["direct_trace"] and b["compact_decode"], "different streams")
    out = {}
    for label, r in (("previous", a), ("current", b)):
        windows = r["windows"]
        check([(x["first"], x["steps"]) for x in windows] == [(5, 100), (105, 100), (205, 100)]
              and all(0 < x["max_bin_ns"] <= 3_000_000 and x["read"] > 0 and x["write"] > 0
                      for x in windows), "incomplete counter windows")
        out[label] = {key: sum(x[key] for x in windows)/300 for key in ("read", "write", "lane_ns")}
    return out


def experts():
    with (ROOT/"four-compact-experts.jsonl").open() as f:
        meta = json.loads(next(f))
        rows = list(map(json.loads, f))
    keys = ["four_project.so", "four_scales.so"]
    check([r["library"] for r in rows] == (keys+keys[::-1])*3, "unexpected trial order")
    heads = load("four-compact-heads.json")
    check(meta["steps"] == heads["steps"] == list(range(5, 320, 8)) and
          meta["fixture"] == heads["fixture"], "unmatched inputs")
    out = {}
    for key in keys:
        group = [r for r in rows if r["library"] == key]
        check(len({r["sha256"] for r in group}) == 1 and
              all(0 < r["max_bin_ns"] <= 3_000_000 and r["ms"] == [r["median_ms"]] and
                  min(r["read"], r["write"], r["median_ms"]) > 0 for r in group), "invalid expert data")
        out[key] = dict(ms=median(r["median_ms"] for r in group),
                        read=median(r["read"] for r in group)/len(meta["steps"]))
    return out


if __name__ == "__main__":
    print(json.dumps(dict(fixed=workload(""), live=workload("-live"),
                          whole_step=traffic(), experts=experts()), indent=2))
