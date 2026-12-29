"""Compare prescribed release histories to both forms of the eager reference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.native_check import ORDER, STAGES, fp32, metrics
from bench.sequences import cases
from trepannink.engine import VOCAB, WIDTH
from trepannink.loop import _digest
from trepannink.native import Decoder, ROUTE
from trepannink.serve import RELEASE

TV_LIMIT, REGRET_LIMIT, ROUTER_ATOL = .05, .02, 2e-5


def validate(data, tokens):
    n = len(tokens)
    fields = dict(tokens=((n,), "<i4"), states=((n, 338, WIDTH), "<u2"),
                  scores=((n, VOCAB), "<f4"), ids=((n, 48, 8), "<i4"),
                  weights=((n, 48, 8), "<f4"), corrected=((n, 48, 128), "<f4"))
    for key, (shape, dtype) in fields.items():
        a = data[key]
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError(f"invalid {key}")
    if not np.array_equal(data["tokens"], tokens) or ((data["states"] & 0x7f80) == 0x7f80).any():
        raise ValueError("wrong token history or nonfinite activation")
    keys, weights = data["ids"], data["weights"]
    if np.any(keys < 0) or np.any(keys >= 128) or np.any(np.diff(keys, axis=2) <= 0):
        raise ValueError("unexpected expert IDs")
    if np.any(weights < 0) or not np.allclose(weights.sum(2), 8., rtol=1e-5):
        raise ValueError("invalid mixture")
    scores = data["corrected"]
    chosen = np.take_along_axis(scores, keys, axis=2)
    if np.any(chosen.min(2) < np.partition(scores, -8, axis=2)[:, :, -8]):
        raise ValueError("incorrect top eight")


def capture(d, tokens, reference=None):
    d.reset()
    traces = np.empty((len(tokens), 48), ROUTE)
    states = np.empty((len(tokens), 338, WIDTH), "<u2")
    scores = np.empty((len(tokens), VOCAB), "<f4")
    hashes = []
    for i, t in enumerate(tokens):
        chosen, payload, rows = d.step(t, step=i, debug=True, routes=traces[i],
                                     reference=None if reference is None else reference[i])
        if payload[:6*WIDTH] != rows[[126, 210, 294]].tobytes():
            raise RuntimeError("incorrect pass trace")
        hashes.append((chosen, hashlib.sha256(payload).digest()))
        states[i] = rows
        scores[i] = np.frombuffer(payload, "<f4", offset=6*WIDTH)
    if reference is None:
        d.reset()
        for i, t in enumerate(tokens):
            chosen, payload, rows = d.step(t, step=i, debug=True)
            if (chosen, hashlib.sha256(payload).digest()) != hashes[i] or not np.array_equal(rows, states[i]):
                raise RuntimeError(f"graph replay mismatch at {i}")
    result = dict(tokens=np.asarray(tokens, "<i4"), states=states, scores=scores,
                  ids=traces["id"], weights=traces["weight"], corrected=traces["corrected"])
    validate(result, tokens)
    return result


def outcome(x, y):
    """x is the reference. Regret is defined against its probabilities."""
    stats = np.array([metrics(a, b) for a, b in zip(x, y, strict=True)])
    winners = np.column_stack([x.argmax(1), y.argmax(1)])
    mismatch = np.flatnonzero(winners[:, 0] != winners[:, 1])
    margins = []
    for a in (x, y):
        pair = np.partition(a, -2, axis=1)[:, -2:]
        margins.append(pair[:, 1] - pair[:, 0])
    tv, regret = stats.max(0)
    return dict(max_tv=float(tv), max_regret=float(regret),
                tv_at=int(stats[:, 0].argmax()), regret_at=int(stats[:, 1].argmax()),
                median_tv=float(np.median(stats[:, 0])), disagreements=len(mismatch),
                ties=[int(np.count_nonzero(m == 0)) for m in margins],
                mismatches=[dict(at=int(i), ids=winners[i].tolist(), gaps=[float(m[i]) for m in margins],
                                 tv=float(stats[i, 0]), regret=float(stats[i, 1])) for i in mismatch])


def gates(ref, actual):
    changed = (ref["ids"] != actual["ids"]).any(2)
    diff = np.abs(ref["corrected"]-actual["corrected"])
    w = np.abs(ref["weights"]-actual["weights"])[~changed]
    return dict(changes=int(changed.sum()), visits=int(changed.size),
                first_change=np.argwhere(changed)[0].tolist() if changed.any() else None,
                max_score_error=float(diff.max()), max_weight_error=float(w.max()) if w.size else None)


def states(ref, actual):
    err = []
    first = None
    for i, (a, b) in enumerate(zip(ref, actual, strict=True)):
        if first is None and not np.array_equal(a, b):
            first = [i, *np.argwhere(a != b)[0].tolist()]
        x, y = fp32(a), fp32(b)
        err.append(np.linalg.norm(x-y, axis=1)/np.maximum(1e-8, np.linalg.norm(x, axis=1)))
    delta = np.asarray(err)
    by_visit = delta[:, 1:-1].reshape(len(err), 48, 7)
    worst = {}
    for k, name in enumerate(STAGES):
        v = by_visit[:, :, k]
        i, j = map(int, np.unravel_index(v.argmax(), v.shape))
        worst[name] = dict(relative_l2=float(v[i, j]), position=i, visit=j, layer=ORDER[j])
    return dict(first_difference=first, worst=worst, median_final=float(np.median(delta[:, -1])),
                max_final=float(delta[:, -1].max()))


def accepted(cached, anchored):
    return (cached["max_tv"] <= TV_LIMIT and cached["max_regret"] <= REGRET_LIMIT
            and anchored["changes"] == 0 and anchored["max_score_error"] <= ROUTER_ATOL
            and anchored["max_weight_error"] <= ROUTER_ATOL)


def target_receipt(native, references, start, answer):
    """Bind serial predictions on the prescribed path to timed trace bytes."""
    outputs = native["scores"][start:]
    if len(answer) != len(outputs):
        raise ValueError("wrong target length")
    trace = hashlib.sha256()
    for vectors, scores in zip(native["states"][start:], outputs, strict=True):
        trace.update(vectors[[126, 210, 294]].tobytes())
        trace.update(scores.tobytes())
        trace.update(int(scores.argmax()).to_bytes(4, "little"))
    return dict(trace_sha256=trace.hexdigest(), exact=bool(np.array_equal(outputs.argmax(1), answer)),
                errors={k: outcome(v["scores"][start:], outputs) for k, v in references.items()})


def compare(d, root, name, prompt, answer):
    tokens = prompt + answer[:-1]
    native = capture(d, tokens)
    result = dict(case=name, positions=len(tokens), graph_exact=True)
    refs = {}
    for mode in ("cached", "bulk"):
        path = root/f"{name}-{mode}.npz"
        with np.load(path, allow_pickle=False) as artifact:
            ref = dict(artifact)
        validate(ref, tokens)
        refs[mode] = ref
        anchored = capture(d, tokens, ref["states"])
        result[mode] = dict(sha256=_digest(path), scores=outcome(ref["scores"], native["scores"]),
                            gates=gates(ref, native), anchored_gates=gates(ref, anchored),
                            states=states(ref["states"], native["states"]),
                            anchored_states=states(ref["states"], anchored["states"]),
                            isolated_head=outcome(ref["scores"], anchored["scores"]))
        del anchored
    a, b = refs["cached"], refs["bulk"]
    result["reference_spread"] = dict(scores=outcome(a["scores"], b["scores"]),
                                      gates=gates(a, b), states=states(a["states"], b["states"]))
    if answer:
        result["target_matches"] = {k: int(np.sum(v["scores"][len(prompt)-1:].argmax(1) == answer))
                                    for k, v in dict(native=native, **refs).items()}
        result["targets"] = len(answer)
        result["continuation"] = target_receipt(native, refs, len(prompt)-1, answer)
    result["screen_pass"] = accepted(result["cached"]["scores"], result["cached"]["anchored_gates"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("reference", type=Path)
    args = p.parse_args()
    if _digest(args.model/"config.json") != RELEASE:
        p.error("expected release")
    passed = True
    with Decoder(args.model, 512, head_dtype="float32") as d:
        for name, (prompt, answer) in cases(args.model).items():
            result = compare(d, args.reference, name, prompt, answer)
            print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)
            passed &= result["screen_pass"]
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
