"""Compare attention and trace writes on identical four-client decode windows.

Run this file as a script with the four-attention diagnostic package first
on PYTHONPATH. Using python -m from the project root gives priority to the
production decoder. Supply only a trusted local baseline library compiled
against the same headers.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter_ns

from bench.four_routes import CASES, STEPS
from bench.last_note import check, digest
from bench.token_stream import Reader
from trepannink.batch import _Job
from trepannink.engine import ROW_BYTES
from trepannink.gpu_sampling import GpuSampler
from trepannink.lanes import Lanes
from trepannink.loop import _digest
from trepannink.native import Decoder
from trepannink.sampling import Settings
from trepannink.serve import RELEASE

# Each arm occurs once in each position, and each ordered pair of different
# arms occurs once as adjacent trials within a block.
ARMS = ("previous", "current", "previous_direct", "current_direct")
ORDER = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
BLOCK = STEPS // len(ORDER)
WARM = 5


def window(lanes, sampler, pool, read, handle, inputs, states, folder, base, direct, block=BLOCK):
    jobs, readers = [], []
    generated = [[] for _ in range(4)]
    marks = (C.c_uint64*243)()
    lane_ns = attention_ns = gpu_ns = 0
    with ExitStack() as stack:
        for i, (ids, seed) in enumerate(inputs):
            req = base+i
            lanes.restore(i, req)
            job = _Job(ids, block, Settings(), seed, req, sampler, ignore_eos=True)
            if states:
                job.rng.setstate(states[i])
            jobs.append(job)
            readers.append(stack.enter_context(Reader(folder, req, ids, settings=job.settings,
                                                       seed=seed, direct=direct)))

        pending = []
        for j in range(block):
            if j == WARM:
                for f in pending:
                    f.result()
                pending.clear()
                start = perf_counter_ns()
            batch = {i: (job.token, job.request, j, True) for i, job in enumerate(jobs)}
            tick = perf_counter_ns()
            result = lanes.step(batch)
            elapsed = perf_counter_ns()-tick
            if j >= WARM:
                lane_ns += elapsed
                if read is not None:
                    check(read(handle, marks) == 0, "missing timing markers")
                    check(all(x < y for x, y in zip(marks, marks[1:])), "unordered markers")
                    gpu_ns += marks[242]-marks[0]
                    attention_ns += sum(marks[k+1]-marks[k] for k in range(2, 242, 5))
            records = [job.accept(result[i]) for i, job in enumerate(jobs)]
            for f in pending:
                f.result()
            pending = [pool.submit(reader.add, row) for reader, row in zip(readers, records)]
            for i, row in enumerate(records):
                generated[i].append(row.token)
        for f in pending:
            f.result()
    # Include reader drain, close, and any partial-block truncation.
    wall_ns = perf_counter_ns()-start
    check(all(r.count == block for r in readers), "missing records")
    receipt = [r.trace.hexdigest() for r in readers]
    updated = [(ids+generated[i], seed) for i, (ids, seed) in enumerate(inputs)]
    row = dict(request=base, steps=block-WARM, wall_ns=wall_ns, lane_ns=lane_ns,
               attention_ns=attention_ns, gpu_ns=gpu_ns, trace=receipt)
    return row, updated, [job.rng.getstate() for job in jobs]


def verify(folder, trials, reference):
    hashes = {arm: [sha256() for _ in CASES] for arm in ARMS}
    for trial in trials:
        for i, expected in enumerate(trial["trace"]):
            key = trial["request"]+i
            with (folder/f"{key:04d}.bin").open("rb") as f:
                receipt = sha256()
                for _ in range(BLOCK):
                    record = f.read(ROW_BYTES+4)
                    check(len(record) == ROW_BYTES+4, "short capture")
                    receipt.update(record)
                    hashes[trial["arm"]][i].update(record[:-4])
                check(not f.read(1) and receipt.hexdigest() == expected, "bad capture")
    for states in hashes.values():
        check([h.hexdigest() for h in states] == reference, "different serial payloads")


def run(model, fixture, previous, folder):
    check(_digest(model/"config.json") == RELEASE, "release checkpoint only")
    queue = json.loads(fixture.read_bytes())
    source = Path(__file__).parents[1]/"results/four-fork-routes.json"
    report = json.loads(source.read_bytes())
    check(report["fixture"] == digest(queue) and report["steps"] == STEPS, "wrong fixture")
    inputs = [(call["ids"], call["seed"]) for call in (queue[i]["calls"][j] for i, j in CASES)]
    old = C.CDLL(str(previous.resolve(strict=True)))
    old.bench_previous_attention.restype = C.c_void_p
    before = old.bench_previous_attention()
    check(before, "missing previous kernel")
    states, trials = [], []
    with (Decoder(model, 8448, profile=True, block_prefill=True, release_file_cache=True,
                  head_dtype="float32", prefill_window=2048, mma_attention=True,
                  nvfp4_prefill=True, row_major_experts=True) as d,
          GpuSampler() as sampler, ThreadPoolExecutor(4) as pool):
        lanes = Lanes(d, 4)
        choose, read = d.lib.bench_choose_attention, d.lib.bench_four_times
        choose.argtypes = read.argtypes = [C.c_void_p, C.c_void_p]
        build = _digest(Path(d.lib._name))
        for i, (ids, _) in enumerate(inputs):
            lanes.prefill(i, ids[:-1], i)
        for block, order in enumerate(ORDER):
            for i in range(4):
                lanes.checkpoint(i)
            expected = None
            for k in order:
                arm = ARMS[k]
                check(choose(d.handle, before if arm.startswith("previous") else None) == 0,
                      "graph invalidation failed")
                row, updated, next_states = window(lanes, sampler, pool, read, d.handle, inputs,
                                                   states, folder, 4+4*len(trials), arm.endswith("_direct"))
                if expected is None:
                    expected = row["trace"]
                check(row["trace"] == expected, "different predictions or samples")
                row.update(block=block, arm=arm)
                trials.append(row)
                print(block, arm, row["attention_ns"]/row["steps"]/1e6, flush=True)
            # All arms agree. Continue from the last arm's live histories.
            inputs, states = updated, next_states
    reference = report["results"]["recorded"]["payload_sha256"]
    verify(folder, trials, reference)
    return dict(fixture=report["fixture"], payload_sha256=reference, build=build,
                previous=_digest(previous), warm=WARM, trials=trials)


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    for key in ("model", "fixture", "previous", "folder"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    args.folder.mkdir(mode=0o700)
    result = run(args.model, args.fixture, args.previous, args.folder)
    with (args.folder/"summary.json").open("x") as f:
        print(json.dumps(result, indent=2), file=f)
