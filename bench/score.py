"""Offline screen for a paired, single-stream Trepannink vs vLLM claim."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
import re
from statistics import median
import sys


MIN_TOKEN_BYTES = 3 * 2304 * 2 + 200058 * 4 + 4
ARMS = ("vllm", "candidate")
HEADER = """schema source scope model revision tokenizer_sha256 precision device
            host sampling vllm_build candidate_build trace_spec_sha256 repeats cases"""
CASE = """id workload prefix prefix_tokens prompt_sha256 prompt_tokens
          decode_tokens expected_sha256"""
ROW = """case repeat arm start_ns first_ns last_ns done_ns prompt_sha256
         prompt_tokens prefix_tokens decode_tokens output_sha256 ok trace"""
TRACE = "produced consumed dropped bytes verified drained_ns"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def fields(obj, names):
    require(isinstance(obj, dict), "expected JSON object")
    delta = sorted(set(obj).symmetric_difference(names.split()))
    require(not delta, f"missing or unexpected fields {delta}")


def integer(value, minimum=0):
    return type(value) is int and minimum <= value < 2**63


def digest(value, length=64):
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value)


def check_plan(plan):
    fields(plan, HEADER)
    for name, expected in dict(schema="trepannink.paired.v1", scope="end_to_end",
                               model="Inkling-2-Mini", device="GB10", sampling="greedy").items():
        require(plan[name] == expected, f"expected {name}={expected}")
    require(plan["source"] in ("measured", "synthetic"), "invalid source")
    for name in ("host", "precision", "vllm_build", "candidate_build"):
        require(isinstance(plan[name], str) and plan[name].strip(), f"missing {name}")
    require(plan["vllm_build"] != plan["candidate_build"], "builds must be distinct")
    require(digest(plan["revision"], 40), "expected pinned model revision")
    for name in ("tokenizer_sha256", "trace_spec_sha256"):
        require(digest(plan[name]), f"invalid {name}")
    n = plan["repeats"]
    require(integer(n, 2) and n % 2 == 0, "need a positive even repeat count")
    require(isinstance(plan["cases"], list) and plan["cases"], "empty case list")
    seen = set()
    for case in plan["cases"]:
        fields(case, CASE)
        name = case["id"]
        require(isinstance(name, str) and name.strip() and name not in seen, "bad or duplicate case ID")
        seen.add(name)
        require(case["workload"] in ("text", "tool"), f"{name}: invalid workload")
        for key in ("prompt_sha256", "expected_sha256"):
            require(digest(case[key]), f"{name}: invalid {key}")
        require(integer(case["prompt_tokens"], 1) and integer(case["decode_tokens"], 2),
                f"{name}: invalid token counts")
        cached = case["prefix_tokens"]
        require(integer(cached) and cached < case["prompt_tokens"] and
                case["prefix"] == ("warm" if cached else "cold"), f"{name}: invalid prefix")


def check_row(row, case, repeat, arm, previous_end):
    fields(row, ROW)
    require(row["case"] == case["id"] and integer(row["repeat"]) and
            row["repeat"] == repeat and row["arm"] == arm,
            f"expected {case['id']} repeat {repeat} arm {arm}")
    require(row["ok"] is True, "request failed")
    for key in ("prompt_tokens", "prefix_tokens", "decode_tokens"):
        require(integer(row[key]) and row[key] == case[key], f"mismatched {key}")
    require(row["prompt_sha256"] == case["prompt_sha256"], "wrong prompt")
    require(row["output_sha256"] == case["expected_sha256"], "output differs from reference")
    start, first, last, done = times = [row[k] for k in ("start_ns", "first_ns", "last_ns", "done_ns")]
    require(all(map(integer, times)) and previous_end <= start < first < last <= done,
            "invalid or overlapping clock intervals")
    trace = row["trace"]
    if arm == "vllm":
        require(trace is None, "baseline must run without instrumentation")
        return
    fields(trace, TRACE)
    require(all(integer(trace[k]) for k in ("produced", "consumed", "dropped", "bytes", "drained_ns")),
            "invalid trace counters or clock")
    require(trace["verified"] is True and trace["dropped"] == 0 and
            trace["produced"] == trace["consumed"] == row["decode_tokens"], "incomplete trace")
    require(trace["bytes"] >= row["decode_tokens"] * MIN_TOKEN_BYTES, "undersized trace")
    require(last <= trace["drained_ns"] <= done, "consumer drain outside timing window")


def arm_summary(rows):
    tokens = sum(r["decode_tokens"] for r in rows)
    elapsed = sum(r["done_ns"] - r["start_ns"] for r in rows)
    stream = sum(r["last_ns"] - r["first_ns"] for r in rows)
    ttft = sorted((r["first_ns"] - r["start_ns"]) / 1e6 for r in rows)
    return dict(requests=len(rows), generated_tokens=tokens, elapsed_ns=elapsed,
                generated_tokens_per_s=tokens * 1e9 / elapsed,
                after_first_tokens_per_s=(tokens - len(rows)) * 1e9 / stream,
                ttft_median_ms=median(ttft), ttft_p95_ms=ttft[(95 * len(rows) - 1) // 100],
                post_last_ns=sum(r["done_ns"] - r["last_ns"] for r in rows),
                trace_bytes=sum(r["trace"]["bytes"] for r in rows if r["trace"]))


def lower_bound(samples):
    """One-sided 95% sign interval for a population median, exact binomial tail."""
    n = len(samples)
    tail = 0
    result = None
    for k, value in enumerate(sorted(samples)):
        tail += comb(n, k)
        if 20 * tail > 2**n:
            break
        result = value
    return result


def summarize(rows):
    baseline, candidate = (arm_summary(rows[arm]) for arm in ARMS)
    times = {arm: [r["done_ns"] - r["start_ns"] for r in rows[arm]] for arm in ARMS}
    ratios = [Fraction(sum(times["vllm"][i:i+2]), sum(times["candidate"][i:i+2]))
              for i in range(0, len(times["vllm"]), 2)]
    low = lower_bound(ratios)
    overall = Fraction(baseline["elapsed_ns"], candidate["elapsed_ns"])
    return dict(vllm=baseline, candidate=candidate, aggregate_speedup=float(overall),
                balanced_blocks=len(ratios), median_block_speedup=float(median(ratios)),
                median_lower_95=float(low) if low is not None else None,
                speed_criterion_met=overall > 1 and low is not None and low > 1)


def score(lines):
    numbered = enumerate(lines, start=1)
    hasher = sha256()
    line = 0

    def read():
        nonlocal line
        line, raw = next(numbered, (line + 1, None))
        require(raw is not None, "premature end of run")
        hasher.update(raw)
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)

    try:
        plan = read()
        check_plan(plan)
        reports = {}
        previous_end = 0
        for case in plan["cases"]:
            rows = {arm: [] for arm in ARMS}
            for repeat in range(plan["repeats"]):
                for arm in ARMS if repeat % 2 == 0 else reversed(ARMS):
                    row = read()
                    check_row(row, case, repeat, arm, previous_end)
                    previous_end = row["done_ns"]
                    rows[arm].append(row)
            reports[case["id"]] = summarize(rows)
        line += 1
        require(next(numbered, None) is None, "extra row after planned run")
    except ValueError as exc:
        raise ValueError(f"line {line}: {exc}") from exc

    reasons = []
    if plan["source"] != "measured":
        reasons.append("synthetic data")
    elif plan["revision"] == "0" * 40 or plan["host"] == "synthetic":
        reasons.append("placeholder run identity")
    if plan["repeats"] < 12:
        reasons.append("need at least six balanced blocks per case")
    coverage = {(c["workload"], c["prefix"]) for c in plan["cases"]}
    for required in (("text", "cold"), ("tool", "warm")):
        if required not in coverage:
            reasons.append(f"missing {required[1]} {required[0]} workload")
    for name, report in reports.items():
        if not report["speed_criterion_met"]:
            reasons.append(f"{name}: aggregate and 95% median lower bound must both exceed 1")
    return dict(review_eligible=not reasons, reasons=reasons, input_sha256=hasher.hexdigest(),
                plan=plan, results=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="UTF-8 paired JSONL file")
    args = parser.parse_args()
    try:
        with open(args.run, "rb") as stream:
            report = score(stream)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid run: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["review_eligible"] else 1


if __name__ == "__main__":
    sys.exit(main())
