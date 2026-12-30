"""Time four-way routed expert layers and check against serial BF16 outputs.

With bench/roof/build/four first on PYTHONPATH, run this file as a script.
Each library is a trusted local build of four_project.cu linked with moe.o.
"""
from argparse import ArgumentParser
import ctypes as C
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from trepannink.loop import _digest
from trepannink.native import Decoder
from trepannink.serve import RELEASE


def timed(lib, weights, xy, rounds, counters):
    run = lib.bench_four
    run.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
    run.restype = C.c_int
    samples = np.empty(rounds, np.float32)
    window = (C.c_longlong*2)() if counters else None

    def measure():
        if run(weights, xy.ctypes.data, len(xy), rounds, samples.ctypes.data, window):
            raise RuntimeError("four-way MoE check failed")

    pm = {}
    if counters:
        from run import sampling
        from report import integrate
        with TemporaryDirectory() as folder:
            path = Path(folder)/"sample.pm"
            with sampling(path, counters == "sudo"):
                measure()
            rows = [list(map(int, line.split())) for line in path.read_text().splitlines()]
            # Keep the CUDA timings even if the independent counter
            # trace has a gap. Never estimate missing sectors.
            try:
                if abs(window[1]-window[0]-float(samples.sum())*len(xy)*1e6) > 2_000_000:
                    raise ValueError("CUDA and host timing disagree")
                pm = integrate(rows, *window)
            except ValueError as exc:
                pm = dict(counter_error=str(exc))
    else:
        measure()
    return dict(ms=samples.tolist(), median_ms=float(np.median(samples)), **pm)


def replay(model, sample, libraries, stride, rounds, repeat, counters=None):
    if _digest(model/"config.json") != RELEASE:
        raise ValueError("release checkpoint only")
    with np.load(sample, allow_pickle=False) as capture:
        xy = np.ascontiguousarray(capture["xy"][::stride])
        ids = capture["ids"][::stride]
        steps = capture["steps"][::stride].tolist()
        fixture = str(capture["fixture"])
    if (xy.shape != (len(steps), 48, 2, 4, 2304) or xy.dtype != np.uint16 or
            not 0 < len(steps) <= 320 or ids.shape != (len(steps), 48, 4, 8) or
            ids.dtype != np.int32 or not (0 <= ids).all() or not (ids < 128).all()
            or not (np.diff(ids, axis=-1) > 0).all()):
        raise ValueError("invalid capture")
    unique = np.sort(ids.reshape(len(steps), 48, 32), axis=-1)
    counts = 1+(np.diff(unique, axis=-1) != 0).sum(axis=-1)
    sizes = np.array([9/16]*44+[33/32]*4)*2304*(2304+1152)
    print(json.dumps(dict(fixture=fixture, steps=steps, experts_per_visit=float(counts.mean()),
                          weight_bytes_per_step=float((counts@sizes).mean()))), flush=True)
    with Decoder(model, 8448, block_prefill=True, release_file_cache=True, head_dtype="float32",
                 prefill_window=2048, mma_attention=True, nvfp4_prefill=True,
                 row_major_experts=True) as d:
        get = d.lib.bench_four_weights
        get.argtypes = [C.c_void_p]
        get.restype = C.c_void_p
        weights = get(d.handle)
        for r in range(repeat):
            for path in (libraries if r%2 == 0 else libraries[::-1]):
                lib = C.CDLL(str(path.resolve(strict=True)))
                result = timed(lib, weights, xy, rounds, counters)
                print(json.dumps(dict(library=path.name, sha256=_digest(path),
                                      **result)), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("sample", type=Path)
    p.add_argument("libraries", nargs="+", type=Path)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--counters", choices=("user", "sudo"),
                   help="sample L2 sectors with the local ./counters observer in the build folder")
    args = p.parse_args()
    if min(args.stride, args.rounds, args.repeat) < 1:
        p.error("positive arguments required")
    replay(args.model, args.sample, args.libraries, args.stride, args.rounds, args.repeat, args.counters)
