"""Factor the two opt-in schedules on the same binary and fixed input IDs.

Run python -m bench.prefill_factors DEFAULT EXPERTS ATTENTION BOTH.
Keep score_prefill for comparisons that require identical probe payloads.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
from statistics import median

from bench.score_prefill import read


def analyze(streams):
    runs = [read(stream) for stream in streams]
    modes = {"default": (None, False), "experts": (2048, False),
             "attention": (None, True), "both": (2048, True)}
    if len(runs) != len(modes):
        raise ValueError("need all four schedules")
    first, probes, _ = runs[0]
    results = {}
    for (mode, (width, mma)), (header, checks, times) in zip(modes.items(), runs):
        if any(first[k] != header[k] for k in ("binary", "model_config", "repeats")):
            raise ValueError("different binary, checkpoint or repetition count")
        if header["window"] != width or header["mma_attention"] is not mma:
            raise ValueError(f"wrong schedule for {mode}")
        results[mode] = {n: dict(seconds=median(values)/1e9,
                                 probe_id=checks[n][0], same_record=checks[n] == probes[n])
                         for n, values in times.items()}
    return results


if __name__ == "__main__":
    from contextlib import ExitStack
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=4, metavar="FILE")
    args = parser.parse_args()
    with ExitStack() as stack:
        print(json.dumps(analyze([stack.enter_context(p.open()) for p in args.runs]), indent=2))
