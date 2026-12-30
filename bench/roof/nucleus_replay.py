"""Compare both samplers on the actual recorded scores. No model required."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from bench.last_note import check
from bench.report_four import read_live, read_run
from trepannink.engine import ROW_BYTES, VOCAB
from trepannink.gpu_sampling import GpuSampler
from trepannink.loop import _digest
from trepannink.sampling import Settings


def sweep(samplers, inputs):
    """Change the settings, keeping each request's midpoint and draw fixed."""
    results = []
    for t, p in ((.65, .95), (.65, .9999), (1., .95), (1.5, .95), (2., .95), (.65, 1.)):
        setting = Settings(t, p)
        elapsed = [0, 0]
        before = samplers[1].hits
        for j, (scores, u) in enumerate(inputs):
            expected = None
            for first in (j%2, 1-j%2):
                for i in (first, 1-first):
                    start = perf_counter_ns()
                    draw = samplers[i](scores, u, setting)
                    elapsed[i] += perf_counter_ns()-start
                    if expected is None:
                        expected = draw
                    check(expected == draw, "counterfactual decision changed")
        results.append(dict(temperature=t, top_p=p, decisions=2*len(inputs),
                            avoided=samplers[1].hits-before, ns=elapsed))
    return results


def replay(path, *, vary=False):
    if path.is_dir():
        meta, _ = read_live(path/"summary.jsonl")
        folder = path/"captures"
        rows = [r for p in sorted(path.glob("*.json")) for r in json.loads(p.read_bytes())["logs"]]
    else:
        meta, rows, _ = read_run(path)
        folder = path.with_suffix(".captures")
    check(len(rows) == len({r["receipt"]["request"] for r in rows}) == meta["calls"], "incomplete run")
    midpoints, excluded = [], []
    count = single = largest = 0
    times = [[0, 0], [0, 0]]
    with GpuSampler() as original, GpuSampler(small_nucleus=True) as fast:
        samplers = (original, fast)
        for row in rows:
            rec = row["receipt"]
            stem = folder/f"{rec['request']:04d}"
            trace = sha256()
            with stem.with_suffix(".bin").open("rb") as f, stem.with_suffix(".jsonl").open() as log:
                for step in range(rec["records"]):
                    block = f.read(ROW_BYTES+4)
                    check(len(block) == ROW_BYTES+4, "short payload")
                    trace.update(block)
                    frame = json.loads(next(log))
                    expected = (int.from_bytes(block[-4:], "little"), frame["retained"])
                    check((frame["request"], frame["step"], frame["token"]) ==
                          (rec["request"], step, expected[0]), "mismatched frame")
                    scores = np.frombuffer(block, "<f4", VOCAB, ROW_BYTES-4*VOCAB)
                    args = (scores, frame["uniform"], Settings(frame["temperature"], frame["top_p"]))
                    first = count % 2
                    prior = fast.hits
                    for i in (first, 1-first):
                        start = perf_counter_ns()
                        result = samplers[i](*args)
                        times[first][i] += perf_counter_ns()-start
                        check(result == expected, "token or retained count changed")
                    if vary:
                        if step == rec["records"]//2:
                            midpoints.append((scores, frame["uniform"]))
                        if fast.hits == prior:
                            cutoff = float(scores.max())-7*frame["temperature"]
                            excluded.append((int(np.count_nonzero(scores.astype(np.float64) >= cutoff)),
                                             expected[1]))
                    count += 1
                    single += expected[1] == 1
                    largest = max(largest, expected[1])
                check(not log.read() and not f.read(1) and trace.hexdigest() == rec["sha256"], "receipt")
        check(count == meta["generated"], "missing samples")
        result = dict(fixture=meta["fixture"], decoder=meta.get("build"), sampler=_digest(Path(fast._lib._name)),
                      calls=len(rows), decisions=count, single=single, largest=largest,
                      avoided=fast.hits, original_first_ns=times[0], candidate_first_ns=times[1])
        if vary:
            result.update(excluded=excluded, sweep=sweep(samplers, midpoints))
        return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    print(json.dumps(replay(args.path, vary=args.sweep), indent=2))
