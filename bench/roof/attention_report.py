"""Recompute the attention comparison across the four matched windows."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

from bench.last_note import check
from bench.roof.four_attention import ARMS, BLOCK, ORDER, WARM

RESULTS = Path(__file__).resolve().parents[1]/"results"
FIELDS = ("attention_ns", "gpu_ns", "lane_ns", "wall_ns")


def summarize(probe, reference):
    check(probe["fixture"] == reference["fixture"] and
          probe["payload_sha256"] == reference["results"]["recorded"]["payload_sha256"],
          "wrong streams")
    checks = [(i, ARMS[k]) for i, group in enumerate(ORDER) for k in group]
    trials = probe["trials"]
    check([(r["block"], r["arm"]) for r in trials] == checks and probe["warm"] == WARM,
          "wrong trial order or warm-up")
    traces = {}
    rates = {arm: [] for arm in ARMS}
    for i, row in enumerate(trials):
        check(row["request"] == 4+4*i and row["steps"] == BLOCK-WARM, "wrong window")
        check(len(row["trace"]) == 4 and traces.setdefault(row["block"], row["trace"]) == row["trace"],
              "unmatched traces")
        times = [row[k] for k in FIELDS]
        check(0 < times[0] and times == sorted(times), "inconsistent timers")
        rates[row["arm"]].append([ns/row["steps"]/1e6 for ns in times])
    return {arm: {k.replace("_ns", "_ms"): mean(col)
                  for k, col in zip(FIELDS, zip(*rows))} for arm, rows in rates.items()}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, nargs="?", default=RESULTS/"four-attention-windows.json")
    args = p.parse_args()
    probe = json.loads(args.source.read_bytes())
    reference = json.loads((RESULTS/"four-fork-routes.json").read_bytes())
    print(json.dumps(summarize(probe, reference), indent=2))
