"""Scalar top-eight route overlap and hypothetical prefill dispatch costs.

Capture once with python -m bench.route_windows FILE.npz --model MODEL.
Repeat the CPU analysis with python -m bench.route_windows FILE.npz.
Only the JSON summary is intended for publication. The two long cases
share a prefix. These are scalar decisions, not block-kernel timings.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from bench.prefill import prompt
from bench.sequences import cases
from bench.token_stream import digest
from trepannink.loop import _digest
from trepannink.native import Decoder, ROUTE


def capture(path, model):
    count, answer = cases(model)["count"]
    long = prompt()
    if len(count) != 14 or len(long) != 2048:
        raise ValueError("unexpected prompt lengths")
    lib = Path(__file__).resolve().parents[1] / "native/decode/libtrepannink.so"
    data = dict(binary=_digest(lib), model_config=_digest(model/"config.json"),
                count_prompt=digest(count), long_prompt=digest(long))
    with Decoder(model, 2049, packing="both", release_file_cache=True,
                 head_dtype="float32") as decoder:
        route = np.empty(48, ROUTE)
        for name, tokens in (("count", count), ("long", long)):
            decoder.reset()
            ids = np.empty((len(tokens), 48, 8), np.uint8)
            for i, token in enumerate(tokens):
                check = name == "count" and i == len(tokens)-1
                winner, _, _ = decoder.step(token, routes=route, predict=check)
                if check and winner != answer[0]:
                    raise ValueError("unexpected counting decision")
                ids[i] = route["id"]
            data[name] = ids
    with path.open("xb") as f:
        np.savez(f, **data)


def overlaps(ids):
    """Intersection counts per physical layer L6..17 for matched tokens."""
    passes = ids[:, 6:42].reshape(len(ids), 3, 12, 8)
    result = {}
    for a, b in ((1, 2), (2, 3), (1, 3)):
        k = (passes[:, a-1, :, :, None] == passes[:, b-1, :, None, :]).sum((2, 3))
        result[f"{a}-{b}"] = dict(retained=k.sum(0).tolist(),
                                  mean_L6_16=float(k[:, :11].mean()),
                                  mean_L17=float(k[:, 11].mean()))
    return result


def bins(ids):
    return np.stack([np.bincount(v.ravel().astype(np.int64), minlength=128)
                     for v in ids.swapaxes(0, 1)]).astype(np.int64)


def effective_experts(counts):
    """Inverse Simpson index for each visit independently."""
    return counts.sum(-1)**2 / (counts**2).sum(-1)


def pass_loads(ids):
    """Whole-prompt loads. Compare L17 with the mean of visits to L6..16."""
    counts = bins(ids)[6:42].reshape(3, 12, 128)

    def stats(rows):
        return dict(occupied=float((rows > 0).sum(-1).mean()),
                    effective=float(effective_experts(rows).mean()),
                    largest=int(rows.max()), slots=int(rows.sum()))

    return {str(i): dict(L6_16=stats(rows[:11]), L17=stats(rows[11:]))
            for i, rows in enumerate(counts, 1)}


def dispatch(ids, window):
    """Separate bins by window, visit and expert. Keep partial final windows.

    Charge both projections and packed scales once per group. The ideal
    column has unlimited group width within a window. Padding assumes full
    tiles, even if the implementation can specialize short tails.
    """
    if window <= 0:
        raise ValueError("window must be positive")
    counts = np.stack([bins(ids[i:i+window]) for i in range(0, len(ids), window)])
    # Same convention as bench.expert_traffic. Only visits 44..47 use MXFP8.
    weights = 2304 * (2304 + 1152)
    sizes = np.array([weights//2 + weights//16]*44 + [weights + weights//32]*4)

    def reads(groups):
        per_visit = groups.sum((0, 2))
        return dict(groups=int(per_visit.sum()), bytes=int(per_visit @ sizes))

    report = dict(windows=len(counts), slots=ids.size, ideal=reads(counts > 0),
                  effective=float(effective_experts(counts).mean()), singletons=int((counts == 1).sum()),
                  largest=int(counts.max()))
    for width in (4, 8, 16, 32, 64):
        cost = reads((counts+width-1)//width)
        cost["padded_over_actual"] = width*cost["groups"]/ids.size
        report[str(width)] = cost
    return report


def analyse(ids):
    if (ids.ndim != 3 or ids.shape[1:] != (48, 8) or not len(ids)
            or ids.dtype != np.uint8 or ids.max() >= 128
            or np.any(np.diff(np.sort(ids, axis=-1)) == 0)):
        raise ValueError("expected eight distinct uint8 expert IDs per token and visit")
    windows = (32, 64, 128, 256, 512, 1024, 2048)
    return dict(tokens=len(ids), routes_sha256=sha256(ids.tobytes()).hexdigest(),
                overlaps=overlaps(ids), pass_loads=pass_loads(ids),
                dispatch={str(w): dispatch(ids, w) for w in windows})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--model", type=Path, help="create a fresh capture before analysis")
    args = parser.parse_args()
    if args.model:
        capture(args.file, args.model)
    with np.load(args.file, allow_pickle=False) as data:
        count, long = data["count"], data["long"]
        if len(count) != 14 or len(long) != 2048 or data["long_prompt"].item() != digest(prompt()):
            raise ValueError("unexpected capture")
        result = {k: data[k].item() for k in ("binary", "model_config", "count_prompt", "long_prompt")}
        for name, ids in (("count", count), ("pp1024", long[:1024]), ("pp2048", long)):
            result[name] = analyse(ids)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
