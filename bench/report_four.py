"""Check four-client workloads and optionally verify recorded traces on the Spark."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
import struct

from bench.last_note import SETTINGS, check, digest
from bench.token_stream import packed
from trepannink.engine import Record, ROW_BYTES, VOCAB, row_bytes
from trepannink.output import Ink88591, ROWS, SIDECAR, metadata
from trepannink.observe import observe
from trepannink.sampling import Settings


def _reduced(row):
    expected = metadata()
    if not expected.keys().isdisjoint(row):
        check(all(row.get(k) == v for k, v in expected.items()), "invalid output vocabulary")
        return True
    return False


def read_run(path):
    with path.open() as f:
        meta = json.loads(next(f))
        rows = list(map(json.loads, f))
    check(len(rows) == meta["calls"], "incomplete run")
    check(len({r["case"] for r in rows}) == meta["cases"], "case count mismatch")
    events = []
    for i in range(meta["cases"]):
        turns = [r for r in rows if r["case"] == i]
        check(turns and [r["call"] for r in turns] == list(range(len(turns))), "nonconsecutive turns")
        check(all(a["end"] <= b["start"] for a, b in zip(turns, turns[1:])), "overlapping decisions")
        events.extend([(turns[0]["start"], 1), (turns[-1]["end"], -1)])
    active = peak = prev = full = 0
    for t, change in sorted(events):
        if active == 4:
            full += t-prev
        prev = t
        active += change
        peak = max(peak, active)
    check(peak == 4 and min(events)[0] == 0 and prev/1e9 == meta["seconds"], "wrong concurrency or span")
    for k in ("generated", "prompt"):
        check(sum(r[k] for r in rows) == meta[k], "wrong token total")
    check(all(0 <= r["start"] < r["end"] and 0 < r["generated"] <= 1024 for r in rows),
          "bad request")
    check(meta["tokens_s"] == meta["generated"]*1e9/prev, "wrong throughput")
    check(meta["median_ms"] == median(r["end"]-r["start"] for r in rows)/1e6, "wrong latency")
    check(meta["arm"] in ("vllm", "candidate") and 0 <= meta["cached"] < meta["prompt"],
          "invalid arm or cached total")
    if meta["arm"] == "candidate":
        receipts = [r["receipt"] for r in rows]
        check(len({r["request"] for r in receipts}) == len(rows), "reused receipt")
        check(sum(r["cached"] for r in receipts) == meta["cached"], "cache total")
        reduced = _reduced(meta)
        size = ROW_BYTES - (VOCAB-ROWS)*4 if reduced else ROW_BYTES
        for r, log in zip(rows, receipts):
            check(_reduced(log) == reduced, "mixed trace vocabularies")
            check(log["records"] == r["generated"] and log["bytes"] == (size+4)*r["generated"]
                  and 0 <= log["cached"] < r["prompt"], "bad receipt")
    return meta, sorted(rows, key=lambda r: (r["case"], r["call"])), full/prev


def compare(baseline, candidate):
    a, left, fa = read_run(baseline)
    b, right, fb = read_run(candidate)
    check((a["arm"], b["arm"]) == ("vllm", "candidate") and a["fixture"] == b["fixture"],
          "unexpected comparison")
    matched(left, right)
    return dict(speedup=a["seconds"]/b["seconds"], saved_seconds=a["seconds"]-b["seconds"],
                four_active_fraction=dict(vllm=fa, candidate=fb),
                candidate_faster_requests=sum(x["end"]-x["start"] > y["end"]-y["start"]
                                              for x, y in zip(left, right)))


def matched(left, right):
    def work(r):
        return tuple(r[k] for k in ("case", "call", "branch", "prompt", "generated"))
    check(list(map(work, left)) == list(map(work, right)), "different workloads")


def compare_builds(previous, candidate):
    """Separate changes in cache boundaries from changes in decode arithmetic."""
    a, left, _ = read_run(previous)
    b, right, _ = read_run(candidate)
    check(a["arm"] == b["arm"] == "candidate" and a["fixture"] == b["fixture"],
          "expected matched candidates")
    matched(left, right)
    groups = {}
    receipts = [(x["receipt"], y["receipt"]) for x, y in zip(left, right)]
    for label, same in (("same_prefix_length", True), ("changed_prefix_length", False)):
        pairs = [(x, y) for x, y in receipts if (x["cached"] == y["cached"]) == same]
        groups[label] = dict(requests=len(pairs), generated=sum(y["records"] for _, y in pairs),
                             same_trace=sum(x["sha256"] == y["sha256"] for x, y in pairs),
                             same_output=sum(x["output"] == y["output"] for x, y in pairs))
    return dict(speedup=a["seconds"]/b["seconds"], saved_seconds=a["seconds"]-b["seconds"],
                extra_hits=b["cached"]-a["cached"], **groups)


def read_live(path):
    """Validate a complete closed-loop cohort, allowing different branch lengths."""
    with path.open() as f:
        meta = json.loads(next(f))
        rows = list(map(json.loads, f))
    check(meta["arm"] in ("vllm", "candidate") and len(rows) == len({r["key"] for r in rows}) == 4,
          "expected four distinct live cases")
    check(min(r["start"] for r in rows) == 0 and
          max(r["start"] for r in rows) < min(r["end"] for r in rows) and
          max(r["end"] for r in rows)/1e9 == meta["seconds"], "wrong live span")
    for key in ("prompt", "generated", "calls", "tools"):
        check(meta[key] == sum(r[key] for r in rows), "wrong live total")
    if meta["arm"] == "candidate":
        check(meta["cached"] == sum(r["cached"] for r in rows), "wrong live cache total")
    check(0 <= meta["cached"] < meta["prompt"]
          and meta["tokens_s"] == meta["generated"]/meta["seconds"], "wrong live rate")
    return meta, rows


def compare_live(baseline, candidate):
    a, left = read_live(baseline)
    b, right = read_live(candidate)
    check((a["arm"], b["arm"]) == ("vllm", "candidate") and a["fixture"] == b["fixture"]
          and [r["key"] for r in left] == [r["key"] for r in right], "different live cases")
    def summarize(meta, rows):
        return dict(tokens_s=meta["tokens_s"], seconds=meta["seconds"], tools=meta["tools"],
                    generated=meta["generated"], calls=meta["calls"],
                    replies=sum(s == "reply" for r in rows for s in r["status"].values()),
                    errors=sum(len(r["errors"]) for r in rows))
    return dict(vllm=summarize(a, left), candidate=summarize(b, right))


def live_digest(folder):
    """Hash the cohort in case and turn order, excluding scheduling and request IDs."""
    meta, rows = read_live(folder/"summary.jsonl")
    check(meta["arm"] == "candidate", "live trace receipts required")
    ordered = []
    for row in rows:
        data = json.loads((folder/(row["key"]+".json")).read_bytes())
        logs = data["logs"]
        check(data["row"]["id"] == row["key"] and len(logs) == row["calls"] and
              sum(len(x["tokens"]) for x in logs) == row["generated"], "wrong live logs")
        for j, x in enumerate(logs):
            receipt = x["receipt"]
            ordered.append((row["key"], j, x["ids"], x["seed"], x["tokens"],
                            receipt["cached"], receipt["sha256"]))
    return dict(fixture=meta["fixture"], calls=len(ordered), generated=meta["generated"],
                sha256=digest(ordered))


def scheduler_stats(rounds, ticks):
    """Join scheduler decisions to worker intervals, excluding warm-up work."""
    cursor = warm = 0
    previous = {}
    longest = total = held_rounds = held_steps = missed = 0
    prefill_width = [0]*4
    for held, prefill, decode in rounds:
        slots = [*held, *prefill, *(slot for slot, request in decode)]
        check((prefill or decode) and len(slots) == len(set(slots))
              and all(0 <= slot < 4 for slot in slots), "invalid round slots")
        for slot in prefill:
            check(cursor < len(ticks) and ticks[cursor][0] == "prefill", "missing prefill interval")
            cursor += 1
        if decode:
            check(cursor < len(ticks) and ticks[cursor][:2] == ["step", len(decode)],
                  "mismatched decode interval")
            end = ticks[cursor][3]
            cursor += 1
        if warm < 12:
            warm += len(decode)
            check(warm <= 12, "mixed warm-up")
            continue
        total += 1
        held_rounds += bool(held)
        if prefill:
            prefill_width[len(prefill)-1] += 1
        if decode:
            held_steps += bool(held)
            missed += len(held)
            for slot, request in decode:
                if request in previous:
                    longest = max(longest, end-previous[request])
                previous[request] = end
    check(warm == 12 and cursor == len(ticks), "incomplete scheduler log")
    return dict(rounds=total, reader_blocked_rounds=held_rounds,
                reader_blocked_steps=held_steps, reader_blocked_lane_steps=missed,
                prefill_rounds_by_width=prefill_width, max_decode_gap_ms=longest/1e6)


def timing(path):
    """Summarize worker wall times after the four separately salted warm-ups."""
    if path.is_dir():
        folder = path/"captures"
        meta = json.loads((path/"summary.jsonl").read_text().splitlines()[0])
    else:
        folder = path.with_suffix(".captures")
        meta, _, _ = read_run(path)
    check(meta["arm"] == "candidate", "expected candidate timing")
    ticks = json.loads((folder/"ticks.json").read_bytes())
    warm = 12
    prefill_ns = prefilled = prev = 0
    steps, times = [0]*4, [0]*4
    for op, n, start, end in ticks:
        check(prev <= start < end and n > 0 and
              (op == "prefill" or (op == "step" and n <= 4)), "bad worker interval")
        prev = end
        if warm:
            if op == "step":
                warm -= n
                check(warm >= 0, "mixed warm-up")
            continue
        if op == "prefill":
            prefilled += n
            prefill_ns += end-start
        else:
            steps[n-1] += 1
            times[n-1] += end-start
    check(sum(n*w for w, n in enumerate(steps, 1)) == meta["generated"], "wrong step count")
    check(prefilled == meta["prompt"]-meta["cached"]-meta["calls"], "wrong prefill count")
    other = meta["seconds"]-(sum(times)+prefill_ns)/1e9
    check(other >= 0, "worker time exceeds client span")
    result = dict(fixture=meta["fixture"], prefilled=prefilled, prefill_seconds=prefill_ns/1e9,
                  steps_by_width=steps, seconds_by_width=[x/1e9 for x in times], other_seconds=other)
    rounds = folder/"rounds.json"
    if rounds.is_file():
        result["scheduler"] = scheduler_stats(json.loads(rounds.read_bytes()), ticks)
    feedback = folder/"feedback.json"
    if feedback.is_file():
        counts = json.loads(feedback.read_bytes())
        check(set(counts) == {"launched", "committed", "cancelled"}
              and all(type(x) is int and x >= 0 for x in counts.values())
              and counts["launched"] == counts["committed"] + counts["cancelled"],
              "unresolved lane feedback")
        result["feedback_including_warmup"] = counts
    return result


def cache_by_branch(path):
    """Separate cache reuse on each follow-up from reuse inside the initial conversation."""
    if path.is_dir():
        meta, _ = read_live(path/"summary.jsonl")
        rows = []
        for p in path.glob("*.json"):
            data = json.loads(p.read_bytes())
            row = data["row"]
            labels = [branch for branch, part in {"initial": row["initial"], **row["branches"]}.items()
                      for step in part["steps"] if "output_tokens" in step]
            for branch, log in zip(labels, data["logs"], strict=True):
                rows.append(dict(branch=branch, prompt=len(log["ids"]), receipt=log["receipt"]))
    else:
        meta, rows, _ = read_run(path)
    check(meta["arm"] == "candidate" and len(rows) == meta["calls"] and
          sum(r["prompt"] for r in rows) == meta["prompt"] and
          sum(r["receipt"]["cached"] for r in rows) == meta["cached"], "wrong cache comparison")
    out = {}
    for r in rows:
        group = out.setdefault(r["branch"], dict(calls=0, prompt=0, cached=0))
        group["calls"] += 1
        group["prompt"] += r["prompt"]
        group["cached"] += r["receipt"]["cached"]
    return out


def fork_savings(path, fixture=None):
    """Count exact additional hits if we kept the last initial prompt for each case.

    Offline only. Assume no eviction, and no change to subsequent requests or
    existing hits. Actual KV storage, copy time and output drift are unmeasured.
    """
    jobs = []
    if path.is_dir():
        meta, cases = read_live(path/"summary.jsonl")
        for case in cases:
            data = json.loads((path/(case["key"]+".json")).read_bytes())
            logs = data["logs"]
            check(len(logs) == case["calls"] and data["row"]["id"] == case["key"], "wrong case")
            first = data["row"]["initial"]
            if first["status"] == "reply":
                jobs.append((len(first["steps"]), logs))
    else:
        meta, rows, _ = read_run(path)
        plan = json.loads(fixture.read_bytes())
        check(digest(plan) == meta["fixture"], "different fixture")
        for i, job in enumerate(plan):
            calls = job["calls"]
            results = [r for r in rows if r["case"] == i]
            logs = []
            for c, r in zip(calls, results, strict=True):
                check(c["branch"] == r["branch"] and len(c["ids"]) == r["prompt"], "wrong prompt")
                logs.append(dict(ids=c["ids"], receipt=r["receipt"]))
            jobs.append((sum(c["branch"] == "initial" for c in calls), logs))
    check(meta["arm"] == "candidate", "need candidate cache counts")
    return extra_hits(jobs)


def extra_hits(jobs):
    extra = hits = 0
    for cut, logs in jobs:
        check(0 < cut <= len(logs), "missing initial prompt")
        prefix = logs[cut-1]["ids"][:-1]
        n = len(prefix)
        for later in logs[cut:]:
            cached = later["receipt"]["cached"]
            if cached < n < len(later["ids"]) and later["ids"][:n] == prefix:
                hits += 1
                extra += n-cached
    return dict(additional_requests=hits, additional_tokens=extra)


def raw(folder, receipt, ids, seed, sampler, output_map=None):
    import numpy as np
    n = receipt["request"]
    size = row_bytes(output_map)
    check(_reduced(receipt) == (output_map is not None), "wrong trace vocabulary")
    check(receipt["bytes"] == receipt["records"]*(size+4), "wrong trace length")
    rng = random.Random(seed)
    settings = Settings(SETTINGS["temperature"], SETTINGS["top_p"])
    trace, output, prefix = sha256(), sha256(), sha256(packed(ids))
    with (folder/f"{n:04d}.bin").open("rb") as data, (folder/f"{n:04d}.jsonl").open() as frames:
        for step in range(receipt["records"]):
            block = data.read(size+4)
            check(len(block) == size+4, "short row")
            trace.update(block)
            output.update(block[-4:])
            token, = struct.unpack_from("<I", block, size)
            u = rng.random()
            scores = np.frombuffer(block[:-4], "<f4", offset=ROW_BYTES-VOCAB*4)
            chosen, retained = sampler(scores, u, settings)
            if output_map:
                chosen = output_map.token(chosen)
            check(chosen == token, "sampler replay differs")
            row = Record(n, step, len(ids)+step-1, prefix.hexdigest(), settings, seed, u, token,
                         block[:-4], retained, "none", "cuda", output_map)
            frame = observe(row)
            frame.update(head_dtype="float32", seed=seed, temperature=settings.temperature,
                         top_p=settings.top_p, intervention="none", readout="cuda",
                         uniform=u, retained=retained)
            check(json.loads(next(frames)) == frame, "observation differs")
            prefix.update(block[-4:])
        check(not data.read(1) and not frames.readline(), "extra observation")
    check(trace.hexdigest() == receipt["sha256"] and output.hexdigest() == receipt["output"],
          "trace or response hash mismatch")
    return receipt["records"]


def audit(path, fixture=None):
    from trepannink.gpu_sampling import GpuSampler
    if path.is_dir():
        folder = path/"captures"
        receipts = [r for p in path.glob("*.json") for r in json.loads(p.read_bytes())["logs"]]
        meta = json.loads((path/"summary.jsonl").read_text().splitlines()[0])
        check(len(receipts) == meta["calls"], "missing live turns")
    else:
        folder = path.with_suffix(".captures")
        meta, rows, _ = read_run(path)
        queue = json.loads(fixture.read_bytes())
        check(digest(queue) == meta["fixture"], "unexpected fixture")
        receipts = [dict(queue[r["case"]]["calls"][r["call"]], receipt=r["receipt"]) for r in rows]
    check(len({r["receipt"]["request"] for r in receipts}) == meta["calls"], "duplicate receipt")
    reduced = _reduced(meta)
    check((folder/SIDECAR).is_file() == reduced, "missing or unexpected output map")
    output_map = Ink88591((folder/SIDECAR).read_bytes()) if reduced else None
    with GpuSampler() as sampler:
        n = sum(raw(folder, r["receipt"], r["ids"], r["seed"], sampler, output_map) for r in receipts)
    check(n == meta["generated"], "wrong sample count")
    return dict(fixture=meta["fixture"], requests=meta["calls"], resampled=n, verified_bytes=n*(row_bytes(output_map)+4))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--previous", type=Path, help="compare cache boundaries and hashes across builds")
    p.add_argument("--live", action="store_true",
                   help="compare live summaries with --baseline or private run folders with --previous")
    p.add_argument("--fixture", type=Path)
    p.add_argument("--timing", action="store_true", help="summarize local ticks including drain")
    args = p.parse_args()
    if args.live and args.previous:
        if args.baseline or args.fixture or args.timing:
            p.error("use --live --previous on its own with two private run folders")
        print(json.dumps(dict(previous=live_digest(args.previous),
                              current=live_digest(args.candidate)), indent=2))
        raise SystemExit(0)
    if args.baseline:
        report = compare_live if args.live else compare
        print(json.dumps(report(args.baseline, args.candidate), indent=2))
    if args.previous:
        print(json.dumps(compare_builds(args.previous, args.candidate), indent=2))
    if args.timing:
        t = dict(timing(args.candidate), branches=cache_by_branch(args.candidate))
        if args.candidate.is_dir() or args.fixture:
            t["fork_estimate"] = fork_savings(args.candidate, args.fixture)
        print(json.dumps(t, indent=2))
    if (args.fixture or args.candidate.is_dir()) and not args.timing:
        print(json.dumps(audit(args.candidate, args.fixture), indent=2))
