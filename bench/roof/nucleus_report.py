"""Cross-check the small-nucleus runs from their public timing and trace receipts."""
import json
from pathlib import Path

from bench.last_note import check
from bench.report_four import compare, compare_builds, read_live, read_run
from bench.roof.partial_report import timing

ROOT = Path(__file__).resolve().parents[1]/"results"


def load(name):
    return json.loads((ROOT/("four-"+name+".json")).read_bytes())


def replay(data, meta, sampler):
    n = data["decisions"]
    check(data["fixture"] == meta["fixture"] and data["sampler"] == sampler
          and data["decoder"] == meta.get("build") and n == meta["generated"]
          and data["calls"] == meta["calls"] and 0 < data["single"] <= n
          and 0 <= data["avoided"] <= n and data["largest"] >= 1, "sample metadata")
    a, b = data["original_first_ns"], data["candidate_first_ns"]
    check(len(a) == len(b) == 2 and min(a+b) > 0, "missing paired times")
    old, new = [sum(pair)/1e9 for pair in zip(a, b)]
    return dict(avoided=data["avoided"], decisions=n, original_s=old, candidate_s=new, saved_s=old-new)


def summary():
    old = ROOT/"four-bounded.jsonl"
    new = ROOT/"four-nucleus.jsonl"
    base, _, _ = read_run(old)
    meta, _, _ = read_run(new)
    live, _ = read_live(ROOT/"four-bounded-live.jsonl")
    check(base["build"] == meta["build"] and meta["small_nucleus"] and not base.get("small_nucleus")
          and all(base[k] is meta[k] is True for k in ("compact_decode", "direct_trace",
                                                       "partial_tiles", "fork_cache", "row_major")),
          "different decoder settings")
    pair = compare_builds(old, new)
    check(pair == load("nucleus-comparison") and pair["extra_hits"] == 0
          and pair["changed_prefix_length"]["requests"] == 0
          and pair["same_prefix_length"]["same_trace"] == pair["same_prefix_length"]["same_output"]
          == meta["calls"], "replay drift")
    samples, sweep = load("nucleus-samples"), load("nucleus-sweep")
    for k in ("avoided", "single", "largest"):
        check(samples[k] == sweep[k], "different sampler path counts")
    check(len(sweep["excluded"]) + sweep["avoided"] == sweep["decisions"], "fallback count")
    check(len(sweep["sweep"]) == 6 and len({(r["temperature"], r["top_p"]) for r in sweep["sweep"]}) == 6,
          "missing conditions")
    for row in sweep["sweep"]:
        check(0 <= row["avoided"] <= row["decisions"] == 2*meta["calls"]
              and len(row["ns"]) == 2 and min(row["ns"]) > 0, "incomplete sensitivity test")
    clocks, contexts = {}, {}
    for key, item in (("bounded", base), ("nucleus", meta)):
        ticks = load(key+"-timing")
        clocks[key] = timing(item, ticks, load(key+"-audit"))
        clocks[key].update(other=ticks["other_seconds"], decode=sum(ticks["seconds_by_width"]))
        ctx = load(key+"-context")
        counts = contexts[key] = ctx["bins"]
        check(ctx["build"] == item["build"] and ctx["fixture"] == item["fixture"]
              and sum(v["steps"] for v in counts.values()) == clocks[key]["full_steps"]
              and sum(v["ns"] for v in counts.values()) == round(1e9*ticks["seconds_by_width"][-1]),
              "bad context totals")
    before, after = contexts["bounded"], contexts["nucleus"]
    check(before.keys() == after.keys(), "different context bins")
    weighted = sum(before[k]["steps"]*after[k]["ns"]/after[k]["steps"] for k in before)
    return dict(clocks=clocks, vs_previous=pair, vs_vllm=compare(ROOT/"four-vllm.jsonl", new),
                reweighted_ms=weighted/1e6/clocks["bounded"]["full_steps"],
                old_worker_new_other_s=base["seconds"]-clocks["bounded"]["other"]+clocks["nucleus"]["other"],
                saved_fixed=replay(samples, base, meta["sampler"]),
                saved_live=replay(load("nucleus-live"), live, meta["sampler"]),
                rerun=replay(sweep, meta, meta["sampler"]))


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2))
