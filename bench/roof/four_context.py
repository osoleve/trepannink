"""Bin fixed replay steps by mean attended context, without inferring lane order."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from bench.last_note import check
from bench.report_four import read_run, timing


def bins(rows, ticks):
    """Use only four-wide steps whose four requests and length bin are certain."""
    # Worker and HTTP clocks are monotonic, but only HTTP times were rebased.
    # All post-warmup worker intervals lie inside the HTTP span.
    first_origin = ticks[-1][3]-max(r["end"] for r in rows)
    last_origin = ticks[0][2]
    check(first_origin <= last_origin, "worker outside client span")
    full = []
    counts = Counter()
    for op, width, start, end in ticks:
        if op != "step" or width != 4:
            continue
        # Even the latest possible request start precedes the step and
        # even the earliest possible request end follows it.
        group = [j for j, r in enumerate(rows)
                 if r["start"]+last_origin <= start and end <= r["end"]+first_origin]
        check(len(group) <= 4, "overlapping clients")
        if len(group) < 4:
            group = []
        counts.update(group)
        full.append((group, end-start))

    seen = Counter()
    steps, elapsed = Counter(), Counter()
    for group, ns in full:
        label = "uncertain"
        if group:
            # All known earlier steps contributed one token to this
            # request. All known later steps still need to fit.
            low = sum(rows[j]["prompt"]+seen[j] for j in group)
            high = low+sum(rows[j]["generated"]-counts[j] for j in group)
            check(all(rows[j]["generated"] >= counts[j] for j in group), "too many assigned steps")
            a, b = (min(5, (n-1)//4096) for n in (low, high))
            if a == b:
                label = str(1024*(a+1)) if a < 5 else "over_5120"
            seen.update(group)
        steps[label] += 1
        elapsed[label] += ns
    return dict(origin_uncertainty_ns=last_origin-first_origin,
                bins={k: dict(steps=n, ns=elapsed[k]) for k, n in sorted(steps.items())})


def report(path):
    meta, rows, _ = read_run(path)
    timing(path)  # Verify step counts and warm-up accounting.
    ticks = json.loads((path.with_suffix(".captures")/"ticks.json").read_bytes())
    warm = 12
    for i, (op, width, _, _) in enumerate(ticks):
        if op == "step":
            warm -= width
        if warm == 0:
            break
    return dict(fixture=meta["fixture"], build=meta["build"], **bins(rows, ticks[i+1:]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    print(json.dumps(report(parser.parse_args().path), indent=2))
