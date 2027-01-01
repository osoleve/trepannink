"""Measure whole four-token steps on the same streams as four_capture.

Run from bench/roof/build with the production package on PYTHONPATH.
For --stages start in bench/roof/build/four with that directory first
on PYTHONPATH, as in bench/four.md.
The reader writes all records to a private output directory.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
from time import sleep, time_ns

from bench.four_routes import CASES, STEPS
from bench.last_note import check, digest
from bench.roof.report import integrate
from bench.roof.run import sampling
from bench.token_stream import Reader
from trepannink.batch import _Job
from trepannink.engine import ROW_BYTES
from trepannink.gpu_sampling import GpuSampler
from trepannink.lanes import Lanes
from trepannink.loop import _digest
from trepannink.native import Decoder
from trepannink.sampling import Settings
from trepannink.serve import RELEASE


def run(model, fixture, folder, counters, stages=False, direct=False, compact=False):
    check(_digest(model/"config.json") == RELEASE, "release checkpoint only")
    queue = json.loads(fixture.read_bytes())
    reference = Path(__file__).resolve().parents[1]/"results/four-fork-routes.json"
    report = json.loads(reference.read_bytes())
    check(report["fixture"] == digest(queue) and report["steps"] == STEPS, "wrong fixture")
    jobs, readers, hashes = [], [], []
    windows = []
    with (Decoder(model, 8448, profile=stages, block_prefill=True, release_file_cache=True, head_dtype="float32",
                  prefill_window=2048, mma_attention=True, nvfp4_prefill=True,
                  row_major_experts=True, compact_decode=compact) as d, GpuSampler() as sampler, ExitStack() as stack):
        lanes = Lanes(d, 4)
        build = _digest(Path(d.lib._name))
        if stages:
            read_times = d.lib.bench_four_times
            read_times.argtypes = [C.c_void_p, C.POINTER(C.c_uint64)]
            read_times.restype = C.c_int
            marks = (C.c_uint64*243)()
        for i, (case, call) in enumerate(CASES):
            item = queue[case]["calls"][call]
            ids = item["ids"]
            jobs.append(_Job(ids, STEPS, Settings(), item["seed"], i, sampler, ignore_eos=True))
            readers.append(stack.enter_context(Reader(folder, i, ids, settings=Settings(),
                                                      seed=item["seed"], direct=direct)))
            hashes.append(sha256())
            lanes.prefill(i, ids[:-1], i)
            lanes.checkpoint(i)

        def consume(i, row):
            readers[i].add(row)
            hashes[i].update(row.payload)

        with ThreadPoolExecutor(4) as pool:
            # Each stream has at most one background reader. Drain each
            # window before stopping the clock so no reader work escapes.
            for a, b in ((0, 5), (5, 105), (105, 205), (205, 305), (305, STEPS)):
                timed = b-a == 100
                pm = folder/f"{a}.pm"
                observe = sampling(pm, counters == "sudo") if timed and counters else nullcontext()
                with observe:
                    sleep(.01)
                    pending = []
                    start = time_ns()
                    step_ns = 0
                    totals = dict.fromkeys(("embedding", "pre", "attention", "mid", "experts",
                                            "post", "final_with_head"), 0)
                    for step in range(a, b):
                        inputs = {i: (job.token, i, step, True) for i, job in enumerate(jobs)}
                        tick = time_ns()
                        values = lanes.step(inputs)
                        step_ns += time_ns()-tick
                        if timed and stages:
                            check(read_times(d.handle, marks) == 0, "failed to read markers")
                            delta = [y-x for x, y in zip(marks, marks[1:])]
                            check(min(delta) > 0, "unordered markers")
                            layers = [sum(delta[i:-1:5]) for i in range(1, 6)]
                            for name, ns in zip(totals, [delta[0], *layers, delta[-1]]):
                                totals[name] += ns
                        records = [job.accept(values[i]) for i, job in enumerate(jobs)]
                        for fut in pending:
                            fut.result()
                        pending = [pool.submit(consume, i, row) for i, row in enumerate(records)]
                    for fut in pending:
                        fut.result()
                    end = time_ns()
                    sleep(.01)
                if timed:
                    window = dict(first=a, steps=b-a, lane_ns=step_ns, elapsed_ns=end-start)
                    if stages:
                        window["stage_ns"] = totals
                    if counters:
                        rows = [list(map(int, line.split())) for line in pm.read_text().splitlines()]
                        try:
                            window.update(integrate(rows, start, end))
                        except ValueError as exc:
                            window["counter_error"] = str(exc)
                    windows.append(window)
                    print(window, flush=True)
    payloads = [h.hexdigest() for h in hashes]
    check(payloads == report["results"]["recorded"]["payload_sha256"], "different trajectories")
    for reader in readers:
        check(reader.count == STEPS and
              reader.path.with_suffix(".bin").stat().st_size == STEPS*(ROW_BYTES+4), "short capture")
    return dict(fixture=report["fixture"], payload_sha256=payloads, windows=windows, build=build,
                direct_trace=direct, compact_decode=compact)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("model", "fixture", "folder"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--counters", choices=("user", "sudo"))
    mode.add_argument("--stages", action="store_true", help="time each stage with extra GPU markers")
    parser.add_argument("--direct-trace", action="store_true", help="use Linux O_DIRECT for binary captures")
    parser.add_argument("--compact-decode", action="store_true", help="pack keys and expert scales")
    args = parser.parse_args()
    args.folder.mkdir(mode=0o700)
    result = run(args.model, args.fixture, args.folder, args.counters, args.stages, args.direct_trace, args.compact_decode)
    with (args.folder/"summary.json").open("x") as f:
        print(json.dumps(result, indent=2), file=f)
