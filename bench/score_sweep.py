"""Summarize paired, one-ID latency by input. Keep differing predictions."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median

from trepannink.engine import VOCAB


def summarize(stream):
    header, *data = map(json.loads, stream)
    repeats = header["repeats"]
    if (header["schema"] != "cold-first-id-v1" or type(repeats) is not int
            or repeats <= 0 or repeats % 2 or not header["prompts"]):
        raise ValueError("need a balanced cold sweep")
    slots = {}
    for i, prompt in enumerate(header["prompts"]):
        key = prompt["source"], prompt["length"]
        if key in slots or not re.fullmatch("[0-9a-f]{64}", prompt["sha256"]):
            raise ValueError("duplicate or unpinned input")
        slots[key] = i
    by_prompt = defaultdict(dict)
    arms = ("vllm", "candidate")
    for row in data:
        key = row["source"], row["length"]
        r = row["repeat"]
        if (key not in slots or type(r) is not int or not 0 <= r < repeats
                or r in by_prompt[key] or row["first"] != arms[(r + slots[key]) % 2]):
            raise ValueError("invalid pairing or service order")
        for arm in arms:
            ns, token = row[arm]["ns"], row[arm]["token"]
            if type(ns) is not int or ns <= 0 or type(token) is not int or not 0 <= token < VOCAB:
                raise ValueError("invalid timing or token")
        by_prompt[key][r] = row
    result = []
    for key in slots:
        rows = list(by_prompt[key].values())
        if len(rows) != repeats:
            raise ValueError("incomplete pairs")
        traces = {x["trace_sha256"] for x in rows}
        if (len(traces) != 1 or not re.fullmatch("[0-9a-f]{64}", traces.pop())
                or len({x["candidate"]["token"] for x in rows}) != 1):
            raise ValueError("inconsistent native capture")
        savings = [x["vllm"]["ns"] - x["candidate"]["ns"] for x in rows]
        result.append(dict(source=key[0], length=key[1], pairs=len(rows),
                           median_ms={a: median(x[a]["ns"] for x in rows)/1e6 for a in arms},
                           candidate_wins=sum(v > 0 for v in savings),
                           median_saving_ms=median(savings)/1e6,
                           mismatches=sum(x["vllm"]["token"] != x["candidate"]["token"] for x in rows)))
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    with args.run.open() as stream:
        print(json.dumps(summarize(stream), indent=2))
