"""Post-hoc localization using cached reference traces. Prints aggregate errors."""
import argparse
import json
from pathlib import Path

import numpy as np

from bench.native_check import metrics
from bench.sequences import cases
from bench.validate_release import validate
from trepannink.native import Decoder, WIDTH, ROUTE
from trepannink.serve import RELEASE
from trepannink.loop import _digest


def view(data):
    return np.frombuffer(data, "<f4", offset=6*WIDTH)


def run(d, ref, tokens, start, teacher):
    d.reset()
    base, patched, per_visit = [], [], []
    for i, token in enumerate(tokens):
        target = ref["states"][i]
        if i:
            d._check(d.lib.ink_save_prefix(d.handle))
        overrides = {j: target[7*j+6] for j in range(48)}
        _, payload, _ = d.step(token, mlp_overrides=overrides)
        patched.append(metrics(ref["scores"][i], view(payload)))
        if i:
            d._check(d.lib.ink_restore_prefix(d.handle))
        else:
            d.reset()
        routes = np.empty(48, dtype=ROUTE)
        _, payload, debug = d.step(token, debug=True, routes=routes)
        base.append(metrics(ref["scores"][i], view(payload)))
        switches = np.flatnonzero(np.any(routes["id"] != ref["ids"][i], axis=1))
        changed = np.flatnonzero(np.any(debug != target, axis=1))
        per_visit.append(dict(position=i, changed_visits=switches.tolist(),
                              first_difference=int(changed[0]) if changed.size else None))
        if teacher:
            if i:
                d._check(d.lib.ink_restore_prefix(d.handle))
            else:
                d.reset()
            d.step(token, predict=False, reference=target)

    def summarize(rows):
        a = np.array(rows)
        result = dict(max_tv=float(a[:, 0].max()), max_regret=float(a[:, 1].max()),
                      p95_tv=float(np.quantile(a[:, 0], .95)), mean_tv=float(a[:, 0].mean()),
                      over_05=int((a[:, 0] > .05).sum()))
        if start < len(rows):
            result.update(target_max_tv=float(a[start:, 0].max()), target_max_regret=float(a[start:, 1].max()))
        return result

    worst = np.argsort(-np.asarray(base)[:, 0])[:3]
    return dict(teacher_history=teacher, normal=summarize(base), replace_mlp=summarize(patched),
                worst=[dict(**per_visit[i], tv=base[i][0], patched_tv=patched[i][0]) for i in worst],
                tv=[x[0] for x in base], patched_tv=[x[0] for x in patched])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("reference", type=Path)
    args = p.parse_args()
    if _digest(args.model/"config.json") != RELEASE:
        p.error("expected release")
    with Decoder(args.model, 512, head_dtype="float32") as d:
        for key, (prompt, answer) in cases(args.model).items():
            with np.load(args.reference/f"{key}-cached.npz", allow_pickle=False) as source:
                ref = dict(source)
            tokens = prompt + answer[:-1]
            validate(ref, tokens)
            first = len(prompt)-1 if answer else len(tokens)
            for teacher in (False, True):
                result = run(d, ref, tokens, first, teacher)
                print(json.dumps(dict(case=key, **result), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
