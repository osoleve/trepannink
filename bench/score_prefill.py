"""Compare synchronized native prefill runs, validating the post-prefill probes."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

from bench.prefill import prompt
from bench.token_stream import digest


def read(stream):
    header, *rows = map(json.loads, stream)
    repeats = header["repeats"]
    if type(repeats) is not int or repeats < 1 or len(rows) != 2*(repeats+1):
        raise ValueError("incomplete prefill run")
    if header["capacity"] != 2049:
        raise ValueError("expected capacity 2049")
    ids = prompt()
    checks = {}
    times = {1024: [], 2048: []}
    for i, row in enumerate(rows):
        trial = i//2-1
        length = (1024, 2048)[(trial+i) % 2]
        if (row["length"] != length or row["repeat"] != trial or row["prompt"] != digest(ids[:length])
                or type(row["ns"]) is not int or row["ns"] <= 0):
            raise ValueError("unexpected prefill order, prompt or timing")
        probe = (row["probe"], row["trace"])
        if checks.setdefault(length, probe) != probe:
            raise ValueError("unstable probe")
        if trial >= 0:
            times[length].append(row["ns"])
    return header, checks, times


def compare(before, after):
    a, old_checks, old = read(before)
    b, new_checks, new = read(after)
    if a["model_config"] != b["model_config"] or a["repeats"] != b["repeats"]:
        raise ValueError("different model config or repeat count")
    if old_checks != new_checks:
        raise ValueError("different post-prefill decisions")
    report = {}
    for n in old:
        x, y = median(old[n])/1e9, median(new[n])/1e9
        report[n] = dict(previous_s=x, current_s=y, previous_ids_s=n/x, current_ids_s=n/y,
                         speedup=x/y, repeats=b["repeats"])
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    with args.before.open() as before, args.after.open() as after:
        print(json.dumps(compare(before, after), indent=2))
