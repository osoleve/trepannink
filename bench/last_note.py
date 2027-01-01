"""Replay The Last Note's saved decision workload with four HTTP clients.

The local fixture contains token IDs. Keep it and the generated traces private.
Only hashes, counts and timing summaries are suitable for publication.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import secrets
from statistics import median
import threading
from time import perf_counter_ns as clock

# The first release seed, original and alternate wording for the first tool
# in each task. Put the two long trade cases early to limit drain time.
KEYS = (
    "2cfb87cb080fd6b905cd", "0bfe2af9ee1c9ef5920a", "2d3d51de823803f473f2", "e639308f3241da9b18c8",
    "71beeefa78dbb5a5f5bb", "8b1080dfed1f2e2a4e58", "50ca251be7c5ad839c73", "72328e626d6e6684f2ec",
    "647a0ce7ec41d0169b74", "b1108721eb2975dbc537", "62daa290fe502f0514b1", "b08d04eff0efe6878ca4",
)
MODEL = "inkling-2-mini"
SETTINGS = dict(temperature=0.65, top_p=0.95, max_tokens=1024)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    row = json.loads(path.read_bytes())
    check(digest(row["data"]) == row["digest"], "bad source digest")
    return row["data"]


def extract(folder):
    manifest = read(folder / "manifest.json")
    check(manifest["settings"] == SETTINGS, "unexpected sampling parameters")
    queue = []
    for key in KEYS:
        row = read(folder / "rows" / (key + ".json"))
        cap = read(folder / "private" / "captures" / (key + ".json"))
        check(row["model"] == cap["checkpoint"] == MODEL and row["id"] == cap["id"] == key
              and row["seed"] == cap["seed"] == 1001 and cap["row_digest"] == digest(row),
              "unexpected source")
        calls = []
        for branch in ("initial", "neutral", "source", "direct"):
            part = row["initial"] if branch == "initial" else row["branches"].get(branch)
            if not part:
                continue
            for turn, step in enumerate(part["steps"], 1):
                c = cap["turns"][len(calls)]
                ids = c["ids"]
                check((branch, turn, step["seed"], step["input_digest"]) ==
                      (c["branch"], c["turn"], c["seed"], c["input_digest"])
                      and len(ids) == step["input_tokens"] and digest(ids) == step["token_hash"]
                      and 0 < step["output_tokens"] <= SETTINGS["max_tokens"], "bad decision")
                calls.append(dict(branch=branch, turn=turn, ids=ids, seed=c["seed"],
                                  count=step["output_tokens"]))
        check(len(calls) == len(cap["turns"]), "unused turns")
        queue.append(dict(key=key, calls=calls))
    return queue


def request(port, body):
    conn = HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        conn.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        check(response.status == 200, f"HTTP {response.status}")
        return json.loads(data)
    finally:
        conn.close()


def counters(port):
    conn = HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        conn.request("GET", "/metrics")
        metrics = conn.getresponse().read().decode().splitlines()
    finally:
        conn.close()
    out = {}
    for key in ("prompt_tokens_total", "prefix_cache_hits_total", "generation_tokens_total",
                "num_preemptions_total", "num_requests_running", "num_requests_waiting"):
        line, = (line for line in metrics if line.startswith(f"vllm:{key}{{"))
        out[key] = int(float(line.split()[1]))
    check(not out["num_requests_running"] and not out["num_requests_waiting"], "server busy")
    return out


def replay(queue, port, out, arm, build, *, fork_cache=None, row_major=None, direct=False, compact=False,
           partial_tiles=False, linear_continuations=False, small_sampler=None, ink_8859_1=False):
    check(len(queue) >= 4 and len({x["key"] for x in queue}) == len(queue), "need four distinct cases")
    salt = secrets.token_hex(16)
    barrier = threading.Barrier(5, timeout=60)
    lock = threading.Lock()
    results = []
    first = [dict(SETTINGS, model=MODEL, prompt=x["calls"][0]["ids"], max_tokens=3,
                  seed=77, ignore_eos=True, skip_special_tokens=False, add_special_tokens=False,
                  return_token_ids=True, cache_salt=secrets.token_hex(16)) for x in queue[:4]]
    with ThreadPoolExecutor(4) as workers:
        list(workers.map(lambda p: request(port, p), first))
    before = counters(port) if arm == "vllm" else {}
    print("warm", arm, flush=True)

    def run(index):
        if index < 4:
            barrier.wait()
        job = queue[index]
        for j, call in enumerate(job["calls"]):
            ids, count = call["ids"], call["count"]
            body = dict(SETTINGS, model=MODEL, prompt=ids, seed=call["seed"], max_tokens=count,
                        skip_special_tokens=False, add_special_tokens=False, ignore_eos=True,
                        cache_salt=salt, return_token_ids=True)
            start = clock()
            reply = request(port, body)
            end = clock()
            choice, = reply["choices"]
            check(reply["usage"]["prompt_tokens"] == len(ids)
                  and reply["usage"]["completion_tokens"] == count
                  and len(choice["token_ids"]) == count and choice["finish_reason"] == "length",
                  "response budget mismatch")
            receipt = reply.get("receipt")
            check(bool(receipt) == (arm == "candidate"), "unexpected receipt")
            if receipt:
                from bench.token_stream import digest as output_digest
                check(receipt["output"] == output_digest(choice["token_ids"]), "ID digest mismatch")
            with lock:
                results.append(dict(case=index, call=j, branch=call["branch"], prompt=len(ids),
                                    generated=count, start=start, end=end, receipt=receipt))
                print(index, j, count, round((end-start)/1e9, 3), flush=True)

    with ThreadPoolExecutor(4) as workers:
        futures = [workers.submit(run, i) for i in range(len(queue))]
        barrier.wait()
        for f in futures:
            f.result()
    elapsed = max(r["end"] for r in results)-min(r["start"] for r in results)
    n = sum(r["generated"] for r in results)
    total = sum(r["prompt"] for r in results)
    if arm == "vllm":
        delta = {k: v-before[k] for k, v in counters(port).items()}
        check(delta["prompt_tokens_total"] == total and delta["generation_tokens_total"] == n,
              f"unmatched server traffic {delta}")
        cached = delta["prefix_cache_hits_total"]
    else:
        cached = sum(r["receipt"]["cached"] for r in results)
    origin = min(r["start"] for r in results)
    for r in results:
        r["start"] -= origin
        r["end"] -= origin
    summary = dict(arm=arm, build=build, fixture=digest(queue), cases=len(queue), calls=len(results),
                   generated=n, prompt=total, cached=cached, seconds=elapsed/1e9,
                   tokens_s=n*1e9/elapsed, median_ms=median(r["end"]-r["start"] for r in results)/1e6)
    if arm == "vllm":
        summary["preemptions"] = delta["num_preemptions_total"]
    else:
        summary.update(fork_cache=fork_cache, row_major=row_major, direct_trace=direct, compact_decode=compact)
        if partial_tiles:
            summary["partial_tiles"] = True
        if linear_continuations:
            summary["linear_continuations"] = True
        if ink_8859_1:
            from trepannink.output import metadata
            summary.update(metadata())
        if small_sampler:
            summary.update(small_nucleus=True, sampler=small_sampler)
    print(json.dumps(summary), flush=True)
    with out.open("x") as f:
        for row in [summary, *results]:
            print(json.dumps(row), file=f)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--extract", action="store_true")
    p.add_argument("--port", type=int, default=8004)
    p.add_argument("--build")
    p.add_argument("--candidate", type=Path, help="use the release model in this directory")
    p.add_argument("--no-fork-cache", action="store_true", help="disable parent checkpoints")
    p.add_argument("--tiled-experts", action="store_true", help="use the earlier tiled storage layout")
    p.add_argument("--limit", type=int)
    p.add_argument("--compact-decode", action="store_true", help="pack keys and expert scales for four lanes")
    p.add_argument("--partial-tiles", action="store_true", help="keep prompt tails in the wide NVFP4 pass")
    p.add_argument("--linear-continuations", action="store_true", help="contiguous attention with --partial-tiles")
    p.add_argument("--small-nucleus", action="store_true", help="try a short list before sorting all scores")
    p.add_argument("--direct-trace", action="store_true", help="use Linux O_DIRECT for binary captures")
    p.add_argument("--ink-8859-1", action="store_true", help="experimental 104,530-row output head")
    args = p.parse_args()
    if args.linear_continuations and not args.partial_tiles:
        p.error("--linear-continuations requires --partial-tiles")
    if args.ink_8859_1 and (not args.candidate or args.extract):
        p.error("--ink-8859-1 requires a candidate run")
    if args.tiled_experts and args.compact_decode:
        p.error("compact decode requires row-major experts")
    if (args.tiled_experts or args.no_fork_cache or args.direct_trace or args.compact_decode
            or args.partial_tiles or args.small_nucleus) and (not args.candidate or args.extract):
        p.error("candidate switches require a candidate replay")
    if args.extract:
        with args.out.open("x") as f:
            json.dump(extract(args.source), f)
        return
    queue = json.loads(args.source.read_bytes())[:args.limit]
    if args.candidate:
        from bench.four_server import run
        return run(queue, args.candidate, args.out, row_major=not args.tiled_experts,
                   fork_cache=not args.no_fork_cache, direct=args.direct_trace, compact=args.compact_decode,
                   partial_tiles=args.partial_tiles, small_nucleus=args.small_nucleus,
                   linear_continuations=args.linear_continuations,
                   ink_8859_1=args.ink_8859_1)
    check(args.build, "provide vLLM build")
    replay(queue, args.port, args.out, "vllm", args.build)


if __name__ == "__main__":
    main()
