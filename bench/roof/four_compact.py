"""Count lossless KV packets and potential expert reuse on the four real streams.

Run with the diagnostic package first on PYTHONPATH. Only aggregate statistics
are printed. The local .npz from four_capture.py contains routes and states.
"""
from argparse import ArgumentParser
import ctypes as C
import json
from pathlib import Path

import numpy as np

from bench.four_routes import CASES, STEPS
from bench.last_note import check, digest


def routes(ids):
    # Each physical layer has a separate expert bank. Union over the four
    # lanes first, then over visits to that same layer within a prediction.
    check(ids.ndim == 4 and ids.shape[1:] == (48, 4, 8) and len(ids) > 0 and
          ids.dtype == np.int32 and (ids >= 0).all() and (ids < 128).all() and
          (np.diff(ids, axis=-1) > 0).all(), "invalid routes")
    middle = ids[:, 6:42].reshape(len(ids), 3, 12, 32)
    unique = np.sort(middle, axis=-1)
    counts = 1 + (np.diff(unique, axis=-1) != 0).sum(axis=-1)
    union = np.sort(middle.transpose(0, 2, 1, 3).reshape(len(ids), 12, 96), axis=-1)
    distinct = 1 + (np.diff(union, axis=-1) != 0).sum(axis=-1)
    expert = 2304 * (2304 + 1152) * 9 // 16
    visits = counts.reshape(len(ids), 36)
    # The eleven intervening banks are distinct. Ignore all other traffic.
    gaps = np.stack([visits[:, i+1:i+12].sum(axis=1) for i in range(24)], axis=-1)
    return dict(bytes_per_expert=expert, per_step_visits=float(counts.sum()/len(ids)),
                per_step_distinct=float(distinct.sum()/len(ids)),
                per_step_repeat_bytes=float((counts.sum()-distinct.sum())*expert/len(ids)),
                min_intervening_expert_bytes=int(gaps.min())*expert,
                mean_intervening_expert_bytes=float(gaps.mean())*expert)


def cache(lengths, read):
    # Two kinds of attention at each depth. Compare physical ring slots
    # only within the same lane, length and layer.
    total = np.zeros((2, 2), np.int64)
    packed = np.zeros_like(total)
    exact = np.zeros_like(total)
    compared = np.zeros_like(total)
    for lane, length in enumerate(lengths):
        previous = {}
        for visit in range(48):
            full = int(visit % 6 == 5)
            n = length if full else min(length, 1024)
            x = read(lane, visit, n)
            check(x.shape == (2, n, 8, 128) and x.dtype == np.uint16, "bad head array")
            exponents = (x >> 7) & 255
            lo = exponents.min(axis=-1)
            ok = (lo != 255) & (exponents.max(axis=-1) - lo <= 15)
            total[full] += n*8
            packed[full] += ok.sum(axis=(1, 2))
            if 6 <= visit < 42:
                layer = (visit-6) % 12
                if layer in previous:
                    compared[full] += n*8
                    exact[full] += (x == previous[layer]).all(axis=-1).sum(axis=(1, 2))
                previous[layer] = x
    return {kind: {plane: dict(heads=int(total[f, k]), packable=int(packed[f, k]),
                               compared=int(compared[f, k]), identical=int(exact[f, k]))
                   for k, plane in enumerate(("keys", "values"))}
            for f, kind in enumerate(("sliding", "full"))}


def probe(model, fixture, sample):
    from trepannink.lanes import Lanes
    from trepannink.native import Decoder
    from trepannink.loop import _digest
    from trepannink.serve import RELEASE

    check(_digest(model/"config.json") == RELEASE, "release checkpoint only")
    jobs = json.loads(fixture.read_bytes())
    prompts = [jobs[i]["calls"][j]["ids"][:-1] for i, j in CASES]
    lengths = [len(p) for p in prompts]
    with np.load(sample, allow_pickle=False) as data:
        steps = data["steps"].tolist()
        check(digest(jobs) == str(data["fixture"]) and steps == list(range(5, STEPS, 8))
              and len(data["ids"]) == len(steps), "unmatched capture")
        reuse = routes(data["ids"])
    with Decoder(model, 8448, profile=True, block_prefill=True, release_file_cache=True,
                 head_dtype="float32", prefill_window=2048, mma_attention=True,
                 nvfp4_prefill=True, row_major_experts=True, compact_decode=True) as d:
        lanes = Lanes(d, 4)
        info = d.lib.bench_four_storage
        info.argtypes = [C.c_void_p, C.c_void_p]
        sizes = (C.c_uint64*5)()
        check(info(d.handle, sizes) == 0, "storage read failed")
        allocation = dict(zip(("head_bytes", "tiles", "escapes", "scale_bytes", "reused"), sizes))
        export = d.lib.bench_four_kv
        export.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p]

        def read(lane, visit, n):
            if visit == 0:
                lanes.prefill(lane, prompts[lane], lane)
            x = np.empty((2, n, 8, 128), np.uint16)
            check(export(d.handle, lane, visit, n, x.ctypes.data) == 0, "KV read failed")
            return x

        heads = cache(lengths, read)
    return dict(fixture=digest(jobs), steps=steps, prefix_lengths=lengths, routes=reuse, cache=heads,
                allocation=allocation)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("model", "fixture", "sample"):
        parser.add_argument(name, type=Path)
    print(json.dumps(probe(**vars(parser.parse_args())), indent=2))
