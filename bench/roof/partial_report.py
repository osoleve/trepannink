"""Check the four-client prompt experiments using only the public summaries."""
import json
from math import isclose
from pathlib import Path
from statistics import mean

from bench.last_note import check
from bench.report_four import compare, compare_builds, compare_live, read_live, read_run
from trepannink.engine import ROW_BYTES

ROOT = Path(__file__).resolve().parents[1]/"results"


def get(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def timing(meta, ticks, audit):
    check(audit == dict(fixture=meta["fixture"], requests=meta["calls"], resampled=meta["generated"],
                        verified_bytes=(ROW_BYTES+4)*meta["generated"]), "incomplete audit")
    n, sec = ticks["steps_by_width"], ticks["seconds_by_width"]
    check(ticks["fixture"] == meta["fixture"] and len(n) == len(sec) == 4 and min(n+sec) > 0
          and sum(w*k for w, k in enumerate(n, 1)) == meta["generated"]
          and ticks["prefilled"] == meta["prompt"]-meta["cached"]-meta["calls"]
          and min(ticks["prefill_seconds"], ticks["other_seconds"]) >= 0
          and isclose(sum(sec)+ticks["prefill_seconds"]+ticks["other_seconds"], meta["seconds"]),
          "inconsistent worker times")
    return dict(full_steps=n[-1], full_ms=1000*sec[-1]/n[-1], prefill=ticks["prefill_seconds"],
                seconds=meta["seconds"], tokens_s=meta["tokens_s"])


def summarize(label):
    control = label == "standalone"
    name = "four-"+label
    previous = "four-compact" if control else "four-standalone"
    fixed = ROOT/(name+".jsonl")
    live = ROOT/(name+"-live.jsonl")
    a, rows, _ = read_run(fixed)
    b, _ = read_live(live)
    for item in (a, b):
        check(item["arm"] == "candidate" and item["fork_cache"] and item["compact_decode"]
              and item["direct_trace"] and item.get("partial_tiles", False) == (not control),
              "different configuration")
    check(a["row_major"] and b["standalone"], "wrong layout or live formatting")
    out = dict(fixed=timing(a, get(name+"-timing"), get(name+"-audit")),
               live=timing(b, get(name+"-live-timing"), get(name+"-live-audit")))
    old = ROOT/(previous+".jsonl")
    pair = compare_builds(old, fixed)
    same = pair["same_prefix_length"]
    changed = pair["changed_prefix_length"]
    check(pair == get(name+"-comparison") and same["requests"] + changed["requests"] == a["calls"],
          "inconsistent comparison")
    out["fixed"].update(same)
    out["fixed"]["changed_cache"] = changed
    out["fixed"]["vs_vllm"] = compare(ROOT/"four-vllm.jsonl", fixed)
    sizes = [r["prompt"]-r["receipt"]["cached"]-1 for r in rows]
    tails = [n % 32 for n in sizes if n > 32 and n % 32]
    out["fixed"].update(tails=len(tails), tail_tokens=sum(tails))
    context = get(name+"-context")
    buckets = context["bins"]
    check(context["fixture"] == a["fixture"] and context["build"] == a["build"]
          and context["origin_uncertainty_ns"] >= 0
          and sum(v["steps"] for v in buckets.values()) == out["fixed"]["full_steps"]
          and sum(v["ns"] for v in buckets.values()) == round(get(name+"-timing")["seconds_by_width"][-1]*1e9),
          "inconsistent context bins")
    out["fixed"]["context_ms"] = {k: v["ns"]/v["steps"]/1e6 for k, v in buckets.items()}
    cohorts = get(name+"-live-comparison")
    for side, meta in (("previous", read_live(ROOT/(previous+"-live.jsonl"))[0]), ("current", b)):
        cohort = cohorts[side]
        check(all(cohort[k] == meta[k] for k in ("fixture", "calls", "generated"))
              and len(bytes.fromhex(cohort["sha256"])) == 32, "inconsistent live digest")
    status = compare_live(ROOT/"four-live-vllm.jsonl", live)["candidate"]
    out["live"].update(status, same_trajectory=cohorts["previous"] == cohorts["current"])
    if control:
        check(same["same_trace"] == same["same_output"] == a["calls"] and out["live"]["same_trajectory"],
              "standalone control drifted")
    else:
        first = get(name+"-delta")
        tv = first["total_variation"]
        split = first["divergence"]
        check(first["fixture"] == a["fixture"] and first["calls"] == same["requests"]
              and first["before"] == read_run(old)[0]["build"] and first["after"] == a["build"]
              and all(0 <= first[k] <= first["calls"] for k in ("same_top", "same_draw"))
              and 0 <= split["same_top"] <= split["requests"] == first["calls"]-same["same_output"]
              and 0 <= min(tv.values()) <= max(tv.values()) == tv["maximum"] <= 1, "invalid drift summary")
        out["first"] = first
    return out


def scalar():
    result = {}
    inputs = None
    build = read_run(ROOT/"four-bounded.jsonl")[0]["build"]
    for label in ("control", "bounded"):
        with (ROOT/f"four-bounded-math-{label}.jsonl").open() as f:
            meta = json.loads(next(f))
            data = list(map(json.loads, f))
        check(meta["binary"] == build and meta["steps"] == 11 and meta["nvfp4_prefill"]
              and meta["mma_attention"] and meta["prefill_window"] == 2048 and meta["row_major_experts"]
              and meta.get("partial_tiles", False) == (label == "bounded"), "wrong numerical test mode")
        cases = [(r["case"], r["length"]) for r in data]
        config = [meta[k] for k in ("reference", "config", "forced")]+[cases]
        check(len(set(cases)) == len(cases) == 20 and (inputs is None or config == inputs)
              and all(r["fork"]["exact"] for r in data), "unmatched numerical fixtures or cache drift")
        inputs = config
        result[label] = {key: dict(changed=sum(len(r[key]["changed_ids"]) for r in data),
                                   mean_tv=mean(r[key]["mean_tv"] for r in data),
                                   max_tv=max(r[key]["max_tv"] for r in data))
                         for key in ("fresh", "direct")}
    return result


def rewind():
    a, b = (read_run(ROOT/f"four-{key}.jsonl") for key in ("standalone", "bounded"))
    matched_row, = [(x, y) for x, y in zip(a[1], b[1], strict=True)
                    if x["receipt"]["cached"] != y["receipt"]["cached"]]
    out = {}
    for i, label in enumerate(("control", "bounded")):
        entry = get("four-bounded-rewind-"+label)
        meta, rows, _ = (a, b)[i]
        row = matched_row[i]
        prior, = [r for r in rows if r["case"] == row["case"] and r["call"] == row["call"]-1]
        check(entry["fixture"] == meta["fixture"] and entry["capture_build"] == meta["build"]
              and entry["binary"] == b[0]["build"] and entry["partial_tiles"] == bool(i)
              and (entry["case"], entry["call"]) == (row["case"], row["call"])
              and entry["orders"] == 2 and entry["followup_steps"] == min(8, row["generated"])
              and entry["cached"] == row["receipt"]["cached"]
              and entry["decisions_per_branch"] == prior["generated"]
              and entry["consumed"] == prior["prompt"]-1+prior["generated"]
              and entry["saved"] == prior["prompt"]-1, "inconsistent cache reconstruction")
        out[label] = entry["cached"]
    return out


if __name__ == "__main__":
    report = {key: summarize(key) for key in ("standalone", "partial", "bounded")}
    print(json.dumps(dict(report, scalar=scalar(), rewind=rewind()), indent=2))
