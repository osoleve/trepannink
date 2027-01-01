"""Pair host and device sampling paths on the same decoder and four prompts."""
from argparse import ArgumentParser
from contextlib import ExitStack
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
import struct
from time import perf_counter_ns
from unittest.mock import patch

from bench.four_routes import CASES
from bench.last_note import check, digest
from trepannink.batch import _Job
from trepannink.gpu_sampling import GpuSampler
from trepannink.lanes import Lanes, _Slot
from trepannink.loop import _digest
from trepannink.native import Decoder
from trepannink.sampling import Settings


MODES = ("original", "verified", "device", "feedback")


def trial(lanes, sampler, prompts, window, base, mode, steps):
    jobs = []
    for i, item in enumerate(prompts):
        lanes.restore(i, base+i)
        # The bound public call preserves the original finite check.
        sample = sampler.__call__ if mode == "original" else sampler
        jobs.append(_Job(item["ids"], steps, Settings(), item["seed"]+window,
                         base+i, sample, ignore_eos=True))
    records = []
    start = perf_counter_ns()
    for step in range(steps):
        inputs = {i: (job.token, job.request, step, True) for i, job in enumerate(jobs)}
        if mode in ("original", "verified"):
            result = lanes.step(inputs)
            records.extend(job.accept(result[i]) for i, job in enumerate(jobs))
        else:
            draws = [(job.settings, job.rng.random()) for job in jobs]
            advance = mode == "feedback" and step+1 < steps
            with sampler._batch(draws) as batch:
                result = lanes.step(inputs, sampling=batch, advance=(lambda: True) if advance else None)
            for i, job in enumerate(jobs):
                choice = batch.choices[i]
                records.append(job.accept(result[i], (draws[i][1], choice.token, choice.retained)))
    elapsed = perf_counter_ns()-start
    # Keep verification inside the interval and independent replay hashing outside.
    trace = sha256()
    for row in records:
        trace.update(struct.pack("<IId", row.token, row.retained, row.uniform))
        trace.update(row.payload)
    return elapsed, trace.hexdigest()


def run(model, fixture, steps=16):
    queue = json.loads(fixture.read_bytes())
    reference = Path(__file__).resolve().parents[1]/"results/four-fork-routes.json"
    check(digest(queue) == json.loads(reference.read_bytes())["fixture"], "wrong fixture")
    prompts = [queue[case]["calls"][turn] for case, turn in CASES]
    with (Decoder(model, 8448, block_prefill=True, head_dtype="float32", release_file_cache=True,
                  prefill_window=2048, mma_attention=True, nvfp4_prefill=True,
                  row_major_experts=True, partial_tiles=True, compact_decode=True) as d,
          GpuSampler(small_nucleus=True) as sampler):
        lanes = Lanes(d, 4)
        check(lanes.feedback, "rebuild the decoder and sampler")
        for i, item in enumerate(prompts):
            lanes.prefill(i, item["ids"][:-1], i)
            lanes.checkpoint(i)
        # The synchronous copy ABI is still available in the same build.
        copy = d.lib.ink_four_step
        copy.argtypes = [C.c_void_p, C.POINTER(_Slot)]
        buffers = [C.create_string_buffer(d.row_bytes) for _ in range(4)]
        windows = []
        for window in range(13):
            order = [MODES[(window+k)%4] for k in (0, 1, 3, 2)]
            times, hashes = {}, set()
            for j, mode in enumerate(order):
                with ExitStack() as stack:
                    if mode == "original":
                        stack.enter_context(patch.object(lanes, "_step", copy))
                        stack.enter_context(patch.object(lanes, "_borrow", False))
                        stack.enter_context(patch.object(lanes, "_buffers", buffers, create=True))
                    elapsed, trace = trial(lanes, sampler, prompts, window, 10+window*16+4*j,
                                           mode, steps if window else 4)
                times[mode] = elapsed
                hashes.add(trace)
            check(len(hashes) == 1, f"trace or decision mismatch in window {window}")
            if window:
                windows.append(dict(order=order, elapsed_ns=times, sha256=trace))
        counts = lanes.feedback_counts()
        check(counts["launched"] == counts["committed"] == 3+12*(steps-1)
              and not counts["cancelled"], "unexpected feedback count")
        return dict(fixture=digest(queue), decoder=_digest(Path(d.lib._name)),
                    sampler=_digest(Path(sampler._lib._name)), steps=steps, windows=windows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.fixture), indent=2))
