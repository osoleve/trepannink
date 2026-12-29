"""Compare both native readouts on forced inputs and check them against FP64.

Run python -m bench.precision MODEL [--extra N]. No generated choice becomes
an input. The reference uses the native final BF16 state, so it checks only
the output projection, rounding, softcap and winner selection.
"""
import argparse
import json
from pathlib import Path
import random
import struct

import numpy as np

from trepannink.engine import VOCAB, WIDTH
from trepannink.loop import _SHARD
from trepannink.native import Decoder

FORCED = (11, 22, 33, 11, 220, 15, 13, 20, 33, 11)
# BF16 products are exact in FP32 at normal model magnitudes. One lane
# accumulates 9 products, then adds down trees of depth 3 and 5. Bound
# accumulated error by gamma_17 times the sum of absolute products.
GAMMA = 17 / (2**24 - 17)
CAP_ATOL = 1e-5  # FP32 reciprocal, tanhf and rescale vs FP64 softcap


def inputs(extra):
    if not 0 <= extra <= 246:
        raise ValueError("expected 0 to 246 additional forced inputs")
    rng = random.Random(299)
    return FORCED + tuple(rng.randrange(VOCAB) for _ in range(extra))


def unembedding(root):
    # Decoder has already authenticated this shard. Read the raw tensor
    # independently of its device layout and exclude any padding rows.
    with (root / _SHARD).open("rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        if not 0 < n <= 8 << 20:
            raise ValueError("invalid shard header")
        spec = json.loads(f.read(n))["model.llm.unembed.weight"]
        rows, width = spec["shape"]
        start, end = spec["data_offsets"]
        if (spec["dtype"] != "BF16" or rows < VOCAB or width != WIDTH
                or start < 0 or end-start != 2*rows*WIDTH):
            raise ValueError("unexpected unembedding layout")
        return np.memmap(f, dtype="<u2", mode="r", offset=8+n+start, shape=(VOCAB, WIDTH))


def fp64(words):
    return (words.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def rounded(x):
    """Direct FP64 to BF16 nearest-even, avoiding FP32 double rounding."""
    exponent = np.maximum(np.frexp(x)[1], -125) - 8
    return np.ldexp(np.rint(np.ldexp(x, -exponent)), exponent)


def softcap(x):
    return 30 * np.tanh(x / 30)


def top(scores):
    first = int(scores.argmax())
    peak = float(scores[first])
    rest = scores.copy()
    rest[first] = -np.inf
    second = int(rest.argmax())
    return [first, second, peak-float(rest[second]), int(np.count_nonzero(scores == peak))]


def leaders(scores):
    """Five highest scores, preferring lower IDs for exact ties."""
    return np.argsort(-scores, kind="stable")[:5].tolist()


def tv(a, b):
    def probability(row):
        row = row.astype(np.float64)
        p = np.exp(row-row.max())
        return p / p.sum()
    return float(np.abs(probability(a)-probability(b)).sum() * .5)


def capture(root, ids):
    states = np.empty((len(ids), 338, WIDTH), dtype=np.uint16)
    scores = np.empty((2, len(ids), VOCAB), dtype=np.float32)
    for arm, dtype in enumerate(("float32", "bfloat16")):
        with Decoder(root, len(ids), head_dtype=dtype) as decoder:
            decoder.reset()
            for i, token in enumerate(ids):
                winner, payload, debug = decoder.step(token, step=i, debug=True)
                if debug.dtype != states.dtype or debug.shape != states[i].shape:
                    raise RuntimeError("unexpected debug layout")
                if arm == 0:
                    states[i] = debug
                elif not np.array_equal(states[i], debug):
                    raise RuntimeError(f"hidden state mismatch at position {i}")
                if payload[:6*WIDTH] != debug[[126, 210, 294]].tobytes():
                    raise RuntimeError(f"endpoint mismatch at position {i}")
                row = np.frombuffer(payload, "<f4", offset=6*WIDTH)
                if row.shape != (VOCAB,) or not np.isfinite(row).all() or winner != row.argmax():
                    raise RuntimeError(f"invalid {dtype} scores or winner at position {i}")
                scores[arm, i] = row
    return states[:, -1].copy(), scores


def reference(weights, states, scores, chunk=2048):
    """Check every score, with bounded scratch for the FP64 weight matrix."""
    x = fp64(states)
    absolute = np.abs(x)
    pre, post = np.empty(scores.shape, dtype=np.float64)
    crossings = np.zeros(len(x), dtype=np.int64)
    for start in range(0, len(weights), chunk):
        sl = slice(start, start+chunk)
        w = fp64(weights[sl])
        dot = x @ w.T
        bound = GAMMA * (absolute @ np.abs(w).T)
        if not np.isfinite(dot).all() or not np.isfinite(bound).all():
            raise RuntimeError("nonfinite unembedding reference")
        pre[:, sl] = softcap(dot)
        post[:, sl] = softcap(rounded(dot))
        # The softcap is 1-Lipschitz. For the discontinuous BF16 case
        # instead transform both ends of the FP32 reduction error interval.
        if np.any(np.abs(scores[0, :, sl]-pre[:, sl]) > bound+CAP_ATOL):
            raise RuntimeError("float32 head outside FP64 error interval")
        observed = scores[1, :, sl]
        far = np.abs(observed-post[:, sl]) > CAP_ATOL
        if np.any(far):
            lo = rounded((dot-bound)[far])
            hi = rounded((dot+bound)[far])
            # A score halfway between two valid BF16 outputs is still
            # wrong. Test the nearest discrete projection inside the
            # interval, including cancellation that spans multiple bins.
            actual = observed[far].astype(np.float64)
            with np.errstate(divide="ignore"):
                inverse = 30*np.arctanh(np.clip(actual/30, -1, 1))
            candidate = rounded(np.clip(inverse, lo, hi))
            if np.any(np.abs(actual-softcap(candidate)) > CAP_ATOL):
                raise RuntimeError("bfloat16 head outside FP64 rounding interval")
            crossings += far.sum(axis=1)
    return pre, post, crossings


def compare(weights, states, scores):
    """Process long synthetic runs in groups of 32, keeping all IDs forced."""
    rows = []
    for start in range(0, len(states), 32):
        sl = slice(start, start+32)
        pre, post, crossings = reference(weights, states[sl], scores[:, sl])
        for f, b, p, r, n in zip(*scores[:, sl], pre, post, crossings, strict=True):
            extra = {}
            if len(rows) < len(FORCED):
                extra = dict(fp32_top5=leaders(f), bf16_top5=leaders(b))
            rows.append(dict(position=len(rows), fp32=top(f), bf16=top(b), tv=tv(f, b),
                             fp64=top(p), fp64_rounded=top(r), tv_vs_fp64=[tv(f, p), tv(b, r)],
                             max_error=[float(np.max(np.abs(f-p))), float(np.max(np.abs(b-r)))],
                             rounding_sensitive=int(n), **extra))
    return rows


def report(rows):
    return dict(positions=len(rows), identical_debug=True,
                top_fields=["first_id", "second_id", "gap", "tied_at_max"],
                reference_pairs=["fp32 vs fp64", "bf16 vs rounded fp64"],
                changed_winners=sum(r["fp32"][0] != r["bf16"][0] for r in rows),
                tied_positions={k: sum(r[k][3] > 1 for r in rows) for k in ("fp32", "bf16")},
                max_tv=max(r["tv"] for r in rows),
                max_tv_vs_fp64=np.max([r["tv_vs_fp64"] for r in rows], axis=0).tolist(),
                max_error=np.max([r["max_error"] for r in rows], axis=0).tolist(),
                rounding_sensitive=sum(r["rounding_sensitive"] for r in rows),
                fixed=rows[:len(FORCED)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--extra", type=int, default=0, help="append 0–246 deterministic inputs")
    args = parser.parse_args()
    ids = inputs(args.extra)
    states, scores = capture(args.model, ids)
    rows = compare(unembedding(args.model), states, scores)
    print(json.dumps(report(rows), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
