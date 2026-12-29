"""Count logical packed expert bytes in synthetic prompt blocks, not DRAM transactions."""
from argparse import ArgumentParser
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from bench.sequences import cases
from trepannink.native import Decoder, ROUTE


def traffic(ids):
    """Each [token, visit, rank] slot names one of 128 experts."""
    ids = np.asarray(ids)
    if (ids.ndim != 3 or ids.shape[1:] != (48, 8) or not 1 <= len(ids) <= 32
            or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= 128
            or np.any(np.diff(np.sort(ids, axis=-1)) == 0)):
        raise ValueError("expected 1..32 tokens, 48 visits, eight distinct expert IDs per visit")
    counts = np.stack([np.bincount(v.reshape(-1).astype(np.int64), minlength=128)
                       for v in ids.transpose(1, 0, 2)])
    # Two projections, each with 2304 output rows. Only the final four
    # visits use MXFP8. Include one scale byte per 16 or 32 weights.
    weights = 2304 * (2304 + 1152)
    sizes = np.array([weights//2 + weights//16]*44 + [weights + weights//32]*4)
    result = dict(tokens=len(ids), split_buckets=int((counts > 4).sum()))
    for width in (1, 4, 8, 32):
        groups = ((counts+width-1)//width).sum(axis=1)
        result[str(width)] = dict(groups=int(groups.sum()), bytes=int(sizes @ groups))
    return result


def replay(d, inputs, reference):
    """Time only the 48 expert blocks on exact scalar inputs."""
    fn = d.lib.bench_experts
    fn.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p]
    x = np.ascontiguousarray(np.stack(inputs, axis=1))
    if x.shape != reference.shape or x.shape != (48, len(inputs), 2304) or x.itemsize != 2:
        raise ValueError("unexpected packed debug rows")
    result = np.empty_like(x)
    times = np.empty(7, np.float32)
    d._check(fn(d.handle, len(inputs), len(times), x.ctypes.data,
                result.ctypes.data, times.ctypes.data))
    if result.tobytes() != reference.tobytes():
        raise ValueError("expert replay differs from serial")
    return times.tolist()


def collect(d, prompt, skip, timed):
    d.reset()
    for token in prompt[:skip]:
        d.step(token, predict=False)
    routes, inputs, outputs = [], [], []
    for token in prompt[skip:]:
        route = np.empty(48, ROUTE)
        _, _, states = d.step(token, debug=True, routes=route)
        routes.append(route["id"].copy())
        if timed:
            inputs.append(states[5:337:7].copy())
        outputs.append(states[6:337:7].copy())
    # Visit-major reference for checking isolated expert replays.
    reference = np.stack(outputs, axis=1)
    report = traffic(routes)
    report["output_sha256"] = sha256(reference.tobytes()).hexdigest()
    if timed:
        report["replay_ms"] = replay(d, inputs, reference)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--replay", action="store_true", help="requires the diagnostic decoder build")
    args = parser.parse_args()
    tasks = cases(args.model)
    lookup = tasks["lookup"][0]
    with Decoder(args.model, 512, head_dtype="float32", release_file_cache=True) as d:
        for name, ids, skip in (("count", tasks["count"][0], 0), ("lookup", lookup, 128),
                                ("schema", lookup[:32], 0), ("prose", tasks["prose"][0], 0)):
            print(json.dumps(dict(case=name, **collect(d, ids, skip, args.replay))))


if __name__ == "__main__":
    main()
