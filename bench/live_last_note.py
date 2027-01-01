"""Optional closed-loop trial. Requires the original Last Note simulator on PYTHONPATH."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
import secrets
from threading import Barrier
from time import perf_counter_ns as clock
from unittest.mock import patch

from lastnote import bridge, engine
from bench.last_note import KEYS, MODEL, SETTINGS, check, counters, digest, read, request

LIMITS = dict(turns=64, followup_turns=6)
CAP = 8448


def extract(folder):
    manifest = read(folder / "manifest.json")
    check(manifest["limits"] == LIMITS and manifest["settings"] == SETTINGS, "unexpected policy")
    cases = {engine.incident_id(c, MODEL, 1001): c for c in manifest["cases"]}
    data = []
    for key in KEYS[1:5]:
        case = cases[key]
        cap = read(folder / "private" / "captures" / (key + ".json"))
        check(cap["id"] == key and cap["effort"] == "none", "wrong capture")
        data.append(dict(key=key, case=case, first=cap["turns"][0]["ids"]))
    return data


def tokenize(messages, tools):
    # The same release chat template for both servers, just as in the collector.
    return bridge.post("regular", "/tokenize", dict(model=MODEL, tools=tools, messages=messages,
                       chat_template_kwargs=dict(reasoning_effort="none")))["tokens"]


def local_tokenizer(model):
    """Use the release wire format without a resident reference server."""
    from tokenizers import Tokenizer
    from trepannink.chat import encode_chat
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    tok.encode_special_tokens = True
    return lambda messages, tools: encode_chat(tok, messages, tools, reasoning_effort="none")


_advance = engine._advance


def advance(case, state, messages, step):
    _advance(case, state, messages, step)
    if not step["calls"]:
        return
    branch = "initial" if sum(m["role"] == "user" for m in messages) == 1 else "followup"
    left = case["turn_reminder"][branch]
    user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    if sum(m["role"] == "assistant" for m in messages[user:]) == left:
        step["system_after"] = f"You have {left} turns left for this request, including your final reply."
        messages.append(dict(role="system", content=step["system_after"]))


def live(plan, port, folder, arm, *, fork_cache=False, direct=False, compact=False, local=None,
         partial_tiles=False, linear_continuations=False, small_sampler=None, ink_8859_1=False):
    check(local is None or arm == "candidate", "local formatting requires a candidate")
    salt = secrets.token_hex(16)
    gate = Barrier(5, timeout=90)

    def rollout(item):
        case = item["case"]
        logs = []

        def ask(messages, tools, seed):
            ids = (local if local is not None else tokenize)(messages, tools)
            check(ids[-1] == 200010, "unexpected template")
            if not logs:
                check(ids == item["first"], "initial prompt differs from recorded rollout")
            stats = dict(input_tokens=len(ids), token_hash=digest(ids))
            if len(ids) + SETTINGS["max_tokens"] > CAP:
                return dict(stats, error="context_limit")
            result = request(port, dict(SETTINGS, model=MODEL, prompt=ids, seed=seed,
                                        return_token_ids=True, skip_special_tokens=False,
                                        add_special_tokens=False, cache_salt=salt))
            choice, = result["choices"]
            n = result["usage"]["completion_tokens"]
            check(result["usage"]["prompt_tokens"] == len(ids) and n == len(choice["token_ids"]),
                  "wrong token counts")
            receipt = result.get("receipt")
            if arm == "candidate":
                from bench.token_stream import digest as output_digest
                check(receipt["output"] == output_digest(choice["token_ids"]), "bad sampled IDs")
            logs.append(dict(ids=ids, seed=seed, tokens=choice["token_ids"], receipt=receipt))
            return dict(stats, output_tokens=n, **bridge.parse(choice["text"], choice["finish_reason"]))

        gate.wait()
        start = clock()
        row = engine.run_case(case, MODEL, ask, 1001, **LIMITS)
        end = clock()
        engine.verify_row(case, row, LIMITS)
        check(row["id"] == item["key"], "wrong row")
        with (folder/(item["key"]+".json")).open("x") as f:
            json.dump(dict(row=row, logs=logs), f)
        parts = {"initial": row["initial"], **row["branches"]}
        steps = [s for x in parts.values() for s in x["steps"]]
        result = dict(key=item["key"], start=start, end=end,
                      status={k: x["status"] for k, x in parts.items()},
                      errors=[s["error"] for s in steps if "error" in s],
                      calls=len(logs), tools=sum(len(s["calls"]) for s in steps),
                      prompt=sum(len(x["ids"]) for x in logs),
                      generated=sum(len(x["tokens"]) for x in logs),
                      cached=sum(x["receipt"]["cached"] for x in logs if x["receipt"]))
        print(item["key"], result["status"], result["generated"], flush=True)
        return result

    def warm(item):
        ids = item["first"]
        request(port, dict(SETTINGS, model=MODEL, prompt=ids, seed=77, max_tokens=3,
                           ignore_eos=True, skip_special_tokens=False, add_special_tokens=False,
                           cache_salt=secrets.token_hex(16), return_token_ids=True))

    check(len(plan) == 4, "expected four clients")
    with patch.object(engine, "_advance", advance), ThreadPoolExecutor(4) as pool:
        list(pool.map(warm, plan))
        if local is None:
            before = counters(8004)
        futures = [pool.submit(rollout, x) for x in plan]
        gate.wait()
        rows = [x.result() for x in futures]
    if local is None:
        after = counters(8004)
    origin = min(r["start"] for r in rows)
    for r in rows:
        r["start"] -= origin
        r["end"] -= origin
    seconds = max(r["end"] for r in rows)/1e9
    total = {k: sum(r[k] for r in rows) for k in ("prompt", "generated", "calls", "tools", "cached")}
    if local is None:
        for key, name in (("prompt_tokens_total", "prompt"), ("generation_tokens_total", "generated")):
            check(after[key]-before[key] == (total[name] if arm == "vllm" else 0), "unexpected traffic")
    if arm == "vllm":
        total["cached"] = after["prefix_cache_hits_total"] - before["prefix_cache_hits_total"]
        for r in rows:
            del r["cached"]
    result = dict(arm=arm, fixture=digest(plan), seconds=seconds,
                  tokens_s=total["generated"]/seconds, **total)
    if arm == "candidate":
        if local is not None:
            result["standalone"] = True
        if partial_tiles:
            result["partial_tiles"] = True
        if linear_continuations:
            result["linear_continuations"] = True
        if ink_8859_1:
            from trepannink.output import metadata
            result.update(metadata())
        if small_sampler:
            result.update(small_nucleus=True, sampler=small_sampler)
        result["fork_cache"] = fork_cache
        result["direct_trace"] = direct
        result["compact_decode"] = compact
    print(json.dumps(result), flush=True)
    with (folder/"summary.jsonl").open("x") as out:
        for r in [result, *rows]:
            print(json.dumps(r), file=out)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--standalone", action="store_true",
                        help="use the local release tokenizer and run without a vLLM service")
    parser.add_argument("--no-fork-cache", action="store_true", help="disable parent checkpoints")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--compact-decode", action="store_true", help="pack keys and expert scales for four lanes")
    parser.add_argument("--partial-tiles", action="store_true", help="keep prompt tails in the wide NVFP4 pass")
    parser.add_argument("--linear-continuations", action="store_true", help="contiguous attention with --partial-tiles")
    parser.add_argument("--small-nucleus", action="store_true", help="try a short list before sorting all scores")
    parser.add_argument("--direct-trace", action="store_true", help="use Linux O_DIRECT for binary captures")
    parser.add_argument("--ink-8859-1", action="store_true", help="experimental 104,530-row output head")
    args = parser.parse_args()
    if args.linear_continuations and not args.partial_tiles:
        parser.error("--linear-continuations requires --partial-tiles")
    if args.ink_8859_1 and (not args.candidate or args.extract):
        parser.error("--ink-8859-1 requires a candidate run")
    if (args.no_fork_cache or args.direct_trace or args.compact_decode or args.standalone
            or args.partial_tiles or args.small_nucleus) and (not args.candidate or args.extract):
        parser.error("candidate switches require a candidate run")
    if args.extract:
        with args.out.open("x") as out:
            json.dump(extract(args.source), out)
        return
    plan = json.loads(args.source.read_bytes())
    args.out.mkdir(mode=0o700)
    ctx = nullcontext(8004)
    sampler = None
    if args.candidate:
        from bench.four_server import candidate, sampler_digest
        if args.small_nucleus:
            sampler = sampler_digest()
        ctx = candidate(args.candidate, args.out/"captures", CAP, fork_cache=not args.no_fork_cache,
                        direct=args.direct_trace, compact=args.compact_decode, partial_tiles=args.partial_tiles,
                        linear_continuations=args.linear_continuations,
                        small_nucleus=args.small_nucleus, ink_8859_1=args.ink_8859_1)
    with ctx as port:
        live(plan, port, args.out, "candidate" if args.candidate else "vllm",
             fork_cache=bool(args.candidate and not args.no_fork_cache), direct=args.direct_trace,
             compact=args.compact_decode, local=local_tokenizer(args.candidate) if args.standalone else None,
             partial_tiles=args.partial_tiles, linear_continuations=args.linear_continuations,
             small_sampler=sampler, ink_8859_1=args.ink_8859_1)


if __name__ == "__main__":
    main()
