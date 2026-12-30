"""Recompute the six-pair comparisons from aggregate timings without model access."""
import json
import math
from pathlib import Path
import random
from statistics import mean, median, stdev


def compare(data, key):
    arm = data[key]
    rows = arm["pairs"]
    orders = ["VT"] * 3 + ["TV"] * 3
    random.Random(data["shuffle_seed"]).shuffle(orders)
    if [r["order"] for r in rows] != orders or [r["pair"] for r in rows] != list(range(1, 7)):
        raise ValueError("expected six pairs in the planned order")
    n = data["generated"]
    width = arm["output_rows"]
    if width != {"ink": 104530, "full": 200058}[key]:
        raise ValueError("unexpected output table")
    for r in rows:
        if any(not 0 < r[k]["seconds"] < math.inf for k in "TV"):
            raise ValueError("invalid timing")
        t = r["T"]
        if t["resampled"] != n or t["verified_bytes"] != n*(3*2304*2 + 4*width + 4):
            raise ValueError("incomplete audit")
    saved = [r["V"]["seconds"] - r["T"]["seconds"] for r in rows]
    pct = [100*s/r["V"]["seconds"] for s, r in zip(saved, rows)]
    # Two-sided 95% t critical value with five degrees of freedom.
    half = 2.570581835636305 * stdev(pct)/math.sqrt(6)
    seconds = {k: mean(r[k]["seconds"] for r in rows) for k in "TV"}
    return dict(mean_s=seconds, tokens_s={k: n/v for k, v in seconds.items()},
                wins=sum(s > 0 for s in saved), mean_saved_s=mean(saved),
                saved_pct=pct, mean_saved_pct=mean(pct), median_saved_pct=median(pct),
                descriptive_95_pct=[mean(pct)-half, mean(pct)+half],
                by_order_pct={k: mean(p for p, o in zip(pct, orders) if o == k) for k in ("VT", "TV")},
                leave_one_out_pct=[mean(pct[:i] + pct[i+1:]) for i in range(6)],
                width4_ms=1000*sum(r["T"]["width4_seconds"] for r in rows)
                          /sum(r["T"]["width4_steps"] for r in rows))


def report(data):
    for field in ("fixture_sha256", "output_digest", "vllm", "sha256_sampler"):
        if data["full"][field] != data["ink"][field]:
            raise ValueError(f"different {field}")
    return {name: compare(data, name) for name in ("full", "ink")}


if __name__ == "__main__":
    path = Path(__file__).parent/"results"/"ink-8859-1.json"
    print(json.dumps(report(json.loads(path.read_bytes())), indent=2))
