"""Hold the cold prompt fixed and interleave budgets on both services.

Each permutation of the four requests occurs once. The 96 measured
requests use different cache salts. No concurrency, no prefix hits.
"""
from argparse import ArgumentParser
from hashlib import sha256
from http.server import HTTPServer
from itertools import permutations, product
import json
import os
from pathlib import Path
from random import Random
import secrets
from statistics import median
from threading import Thread

from bench.audit_pairs import raw
from bench.matched import need, request, RELEASE
from bench.sequences import cases
from bench.token_stream import digest, handler
from trepannink.engine import ROW_BYTES
from trepannink.loop import _digest
from trepannink.native import Decoder


def orders():
    choices = list(product(("candidate", "vllm"), (1, 48)))
    result = list(permutations(choices))
    Random(77).shuffle(result)
    return result


def summarize(stream):
    plan, *rows = map(json.loads, stream)
    need(plan["schema"] == "first-budget-v1" and plan["prompt_tokens"] == 14, "wrong fixture")
    need(len(rows) == 96, "incomplete sweep")
    durations = {}
    last = 0
    for i, order in enumerate(orders()):
        for j, (arm, budget) in enumerate(order):
            row = rows[i*4+j]
            need((row["repeat"], row["arm"], row["decode_tokens"]) == (i, arm, budget)
                 and row["prefix_tokens"] == 0 and row["ok"] is True
                 and row["prompt_tokens"] == 14 and row["prompt_sha256"] == plan["prompt_sha256"]
                 and row["output_sha256"] == plan["outputs"][str(budget)], "wrong request or order")
            need(last <= row["start_ns"] < row["first_ns"] <= row["last_ns"] <= row["done_ns"],
                 "overlap or invalid timestamps")
            last = row["done_ns"]
            trace = row["trace"]
            if arm == "candidate":
                need(trace and trace["produced"] == trace["consumed"] == budget
                     and trace["bytes"] == budget*(ROW_BYTES+4) and trace["dropped"] == 0
                     and trace["verified"] is True and row["last_ns"] <= trace["drained_ns"] <= last,
                     "invalid trace")
            else:
                need(trace is None, "unexpected baseline trace")
            durations.setdefault((arm, budget), []).append((row["first_ns"]-row["start_ns"])/1e6)
    result = {}
    for budget in (1, 48):
        a, b = (durations[k, budget] for k in ("candidate", "vllm"))
        result[budget] = dict(native_ms=median(a), vllm_ms=median(b),
                              native_wins=sum(x < y for x, y in zip(a, b)),
                              paired_saving_ms=median(y-x for x, y in zip(a, b)))
    for arm in ("candidate", "vllm"):
        diffs = [x-y for x, y in zip(durations[arm, 48], durations[arm, 1])]
        result[arm] = dict(extra_ms_for_48=median(diffs), longer_slower=sum(x > 0 for x in diffs))
    return result


def measure(model, out, port, build):
    from tokenizers import Tokenizer
    need(_digest(model/"config.json") == RELEASE, "expected release")
    ids, answer = cases(model)["count"]
    need(len(ids) == 14 and len(answer) == 48, "unexpected count fixture")
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    tok.encode_special_tokens = True
    lib = Path(__file__).resolve().parents[1] / "native/decode/libtrepannink.so"
    plan = dict(schema="first-budget-v1", candidate_build=_digest(lib), vllm_build=build,
                model_config=RELEASE, tensor_prefill=True, prompt_tokens=len(ids),
                prompt_sha256=digest(ids), outputs={k: digest(answer[:k]) for k in (1, 48)})
    os.umask(0o077)
    out.mkdir(mode=0o700)
    log = out/"budget.jsonl"
    checksums = {}
    with (Decoder(model, 512, packing="both", block_prefill=True, prefill_window=2048,
                  mma_attention=True, release_file_cache=True, head_dtype="float32") as d,
          log.open("x") as results, (out/"evidence.jsonl").open("x") as evidence,
          HTTPServer(("127.0.0.1", 0), handler(d, tok, out)) as server):
        ports = dict(candidate=server.server_port, vllm=port)
        print(json.dumps(plan), file=results, flush=True)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            schedule = orders()
            for i, order in enumerate([schedule[-1]]+schedule, -1):
                for arm, budget in order:
                    row = request(ports[arm], arm, f"count-{budget}", ids, answer[:budget], 0,
                                  secrets.token_hex(16), tok, checksums, evidence, i)
                    if i >= 0:
                        print(json.dumps(row), file=results, flush=True)
        finally:
            server.shutdown()
            thread.join()
    with log.open() as f:
        report = summarize(f)
    seen = set()
    total = 0
    with (out/"evidence.jsonl").open() as f:
        for e in map(json.loads, f):
            if e["arm"] == "candidate":
                receipt = e["receipt"]
                req = receipt["request"]
                need(req not in seen and receipt["cached"] == 0, "duplicate or warm request")
                seen.add(req)
                expected = answer[:len(e["tokens"])]
                need(e["tokens"] == expected and e["prompt"] == ids, "wrong continuation")
                need(raw(out, receipt, ids, expected) == checksums[e["case"]], "trace changed")
                with (out/f"{req:04d}.bin").open("rb") as binary:
                    need(sha256(binary.read(ROW_BYTES+4)).hexdigest() == checksums["count-1"],
                         "first record differs by budget")
                if e["repeat"] >= 0:
                    total += len(expected)
    need(len(seen) == 50 and total == 1176, "incomplete capture")
    print(json.dumps(dict(input_sha256=_digest(log), verified=True, timed_decisions=total,
                          trace_sha256=checksums, results=report)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--baseline-build", required=True)
    args = parser.parse_args()
    measure(args.model, args.out, args.port, args.baseline_build)
