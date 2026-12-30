"""Measure prefill drift with identical token histories.

Use only on audited fixed captures. Restrict comparisons to matching cache
boundaries and stop once sampled IDs diverge. Print counts and distances,
never prompts or IDs.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean, median
import struct

import numpy as np

from bench.last_note import check
from bench.report_four import matched, read_run
from trepannink.engine import ROW_BYTES, VOCAB


def probabilities(scores):
    # Compare the model distribution at unit temperature before truncation.
    check(np.isfinite(scores).all(), "nonfinite logits")
    weights = np.exp(scores.astype(np.float64) - scores.max())
    return weights / weights.sum()


def base_path(path, row):
    return path.with_suffix(".captures") / f'{row["receipt"]["request"]:04d}'


def decisions(path, row):
    base = base_path(path, row)
    with base.with_suffix(".jsonl").open() as f:
        for step in range(row["generated"]):
            frame = json.loads(next(f))
            check(frame["request"] == row["receipt"]["request"] and frame["step"] == step
                  and frame["position"] == row["prompt"]-1+step, "wrong record")
            yield tuple(frame[k] for k in ("prefix_sha256", "seed", "uniform", "temperature", "top_p")), frame["token"]


def logits(path, row, step, token):
    base = base_path(path, row)
    with base.with_suffix(".bin").open("rb") as f:
        f.seek(step*(ROW_BYTES+4))
        block = f.read(ROW_BYTES+4)
    check(len(block) == ROW_BYTES+4 and struct.unpack_from("<I", block, ROW_BYTES)[0] == token
          and token < VOCAB, "inconsistent sample")
    return np.frombuffer(block, "<f4", count=VOCAB, offset=ROW_BYTES-4*VOCAB)


def scores(path, row, step, token):
    return probabilities(logits(path, row, step, token))


def split_example(before, after):
    """First split in case order that retains the same two options, in order."""
    a, left, _ = read_run(before)
    b, right, _ = read_run(after)
    check(a["fixture"] == b["fixture"], "different runs")
    matched(left, right)
    for x, y in zip(left, right):
        if x["receipt"]["cached"] != y["receipt"]["cached"]:
            continue
        for step, ((i, t), (j, u)) in enumerate(zip(decisions(before, x), decisions(after, y), strict=True)):
            check(i == j, "different conditioning or sampling")
            if t == u:
                continue
            _, _, draw, temperature, top_p = i
            pair = []
            for path, row, token in ((before, x, t), (after, y, u)):
                values = logits(path, row, step, token).astype(np.float64)
                order = np.argsort(-values, kind="stable")
                p = probabilities(values[order]/temperature)
                if not p[0] < top_p <= p[0]+p[1]:
                    break
                boundary = float(p[0]/(p[0]+p[1]))
                rank = int(draw >= boundary)
                check(order[rank] == token, "CPU reconstruction disagrees with audited sample")
                with base_path(path, row).with_suffix(".jsonl").open() as f:
                    for _ in range(step+1):
                        frame = json.loads(next(f))
                check(frame["retained"] == 2, "GPU retained a different support")
                pair.append((tuple(order[:2]), boundary, rank+1))
            if len(pair) == 2 and pair[0][0] == pair[1][0]:
                return dict(case=x["case"], call=x["call"], step=step, temperature=temperature,
                            top_p=top_p, uniform=draw, same_top_two=True, retained=2,
                            first_mass=[z[1] for z in pair], ranks=[z[2] for z in pair])
            break
    raise ValueError("no two-option split")


def stats(values):
    return dict(mean=mean(values), median=median(values), maximum=max(values)) if values else None


def report(before, after):
    a, left, _ = read_run(before)
    b, right, _ = read_run(after)
    check(a["fixture"] == b["fixture"] and a["arm"] == b["arm"] == "candidate", "different runs")
    matched(left, right)
    distances, splits, prior = [], [], []
    initial = set()
    same_top = same_draw = split_top = 0
    for x, y in zip(left, right):
        if x["receipt"]["cached"] != y["receipt"]["cached"]:
            continue
        for step, ((i, t), (j, u)) in enumerate(zip(decisions(before, x), decisions(after, y), strict=True)):
            check(i == j, "different conditioning or sampling")
            if step and t == u:
                continue
            p, q = scores(before, x, step, t), scores(after, y, step, u)
            tv = float(np.abs(p-q).sum()) / 2
            agree = int(np.argmax(p) == np.argmax(q))
            if not step:
                initial.update((t, u))
                distances.append(tv)
                same_top += agree
                same_draw += t == u
            if t != u:
                prior.append(step)
                splits.append(tv)
                split_top += agree
                break
        else:
            check(x["receipt"]["output"] == y["receipt"]["output"], "inconsistent output hash")
    check(distances, "no matched cache boundaries")
    return dict(fixture=a["fixture"], before=a["build"], after=b["build"], calls=len(distances),
                same_top=same_top, same_draw=same_draw, distinct_openers=len(initial),
                total_variation=stats(distances),
                divergence=dict(requests=len(prior), same_top=split_top, shared_tokens=stats(prior),
                                total_variation=stats(splits)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--example", action="store_true", help="show a two-option split without token IDs")
    args = parser.parse_args()
    print(json.dumps((split_example if args.example else report)(args.before, args.after), indent=2))
