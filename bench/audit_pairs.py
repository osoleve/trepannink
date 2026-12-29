"""Reopen a matched run and verify every timed observation from raw bytes."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from bench import score
from bench.matched import need, check_call, short_counts
from bench.sequences import cases
from bench.token_stream import digest, packed
from trepannink.engine import Record, ROW_BYTES
from trepannink.observe import observe
from trepannink.sampling import Settings


def raw(path, receipt, ids, answers):
    prefix = hashlib.sha256(packed(ids))
    trace = hashlib.sha256()
    request = receipt["request"]
    base = path / f"{request:04d}"
    with base.with_suffix(".bin").open("rb") as binary, base.with_suffix(".jsonl").open() as frames:
        for i, expected in enumerate(answers):
            data = binary.read(ROW_BYTES+4)
            need(len(data) == ROW_BYTES+4, "short row")
            trace.update(data)
            token, = struct.unpack_from("<I", data, ROW_BYTES)
            need(token == expected, "stored ID differs from streamed ID")
            row = Record(request, i, i+len(ids)-1, prefix.hexdigest(), Settings(0, 1),
                         77, 0., token, data[:-4], 1, "none", "cuda")
            passes, scores = row.arrays()
            need(not ((passes & 0x7f80) == 0x7f80).any() and np.isfinite(scores).all()
                 and int(scores.argmax()) == token, "bad capture")
            frame = observe(row)
            frame.update(head_dtype="float32", seed=77, temperature=0, top_p=1,
                         intervention="none", readout="cuda")
            need(json.loads(next(frames)) == frame, "summary differs from payload")
            prefix.update(data[-4:])
        need(not binary.read(1) and not frames.readline(), "extra observation")
    need(trace.hexdigest() == receipt["sha256"], "invalid capture hash")
    need(receipt["bytes"] == len(answers)*(ROW_BYTES+4) and receipt["records"] == len(answers),
         "invalid capture length")
    return trace.hexdigest()


def audit(root, model):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    tok.encode_special_tokens = True
    suite = cases(model)
    suite.update(short_counts(suite))
    with (root/"pairs.jsonl").open("rb") as f:
        result = score.score(f)
    plan = result["plan"]
    need(plan["schema"] == score.V3, "expected exact service plan")
    ids_seen, hashes = set(), {}
    total, size = 0, 0
    with (root/"evidence.jsonl").open() as evidence:
        for case in plan["cases"]:
            name = case["id"]
            ids, answers = suite[name]
            need(digest(ids) == case["prompt_sha256"] and digest(answers) == case["expected_sha256"],
                 "case identity mismatch")
            if name == "lookup":
                check_call(tok, answers)
            for repeat in range(-1, plan["repeats"]):
                for arm in (score.ARMS if repeat < 0 or repeat % 2 == 0 else reversed(score.ARMS)):
                    e = json.loads(next(evidence))
                    need((e["arm"], e["case"], e["repeat"]) == (arm, name, repeat)
                         and e["tokens"] == answers and e["prompt"] == ids, "mismatched evidence")
                    receipt = e["receipt"]
                    cached = case["prefix_tokens"]
                    if arm == "vllm":
                        delta = [a-b for a, b in zip(e["after"], e["before"], strict=True)]
                        need(receipt is None and delta == [len(ids), cached], "bad baseline cache")
                        continue
                    need(receipt["request"] not in ids_seen and receipt["cached"] == cached,
                         "duplicate receipt or bad candidate cache")
                    ids_seen.add(receipt["request"])
                    h = raw(root, receipt, ids, answers)
                    need(hashes.setdefault(name, h) == h, "trace changed on repeat")
                    if repeat >= 0:
                        total += len(answers)
                        size += receipt["bytes"]
        need(not evidence.readline(), "extra requests")
    return dict(verified=True, trace_sha256=hashes, timed_decisions=total, timed_bytes=size,
                matched_requests_including_warmup=len(ids_seen), input_sha256=result["input_sha256"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.run, args.model)))


if __name__ == "__main__":
    main()
