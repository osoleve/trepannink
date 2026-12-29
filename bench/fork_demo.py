"""A reproducible, numerical intervention on synthetic IDs. Use a private folder."""
import argparse
from pathlib import Path

import numpy as np

from bench import compare
from trepannink.__main__ import archive
from trepannink.loop import _digest, _WEIGHTS_BY_CONFIG
from trepannink.native import Decoder


def example(d, root, model):
    root.mkdir(mode=0o700)
    prompt, steps = [11, 22, 33], 8
    d.save_prefix(prompt[:-1])
    source = dict(backend="native", head_dtype=d.head_dtype, requested_steps=steps,
                  checkpoint=_WEIGHTS_BY_CONFIG[_digest(model/"config.json")])
    delta = np.ones(2304, dtype=np.float32)
    def branch(i):
        return (2, delta) if i == 3 else None

    a, b = root/"untouched", root/"pass-two"
    for directory, opts in [(a, {}), (b, dict(edit=branch, intervention="add-one-pass2-step3"))]:
        rows = d.generate(prompt, steps=steps, reuse=True, **opts)
        archive(directory, prompt, rows, provenance=source)
    result = compare.write_report(a, b, prompt, root/"comparison.html", demo=True)
    rows = result["rows"]
    if (len(rows) < 4 or any(r["tv"] or any(p[1] for p in r["passes"]) for r in rows[:3])
            or rows[3]["passes"][0][1] or not rows[3]["passes"][1][1] or not rows[3]["tv"]):
        raise RuntimeError("unexpected first change")
    return result


def window_check(d):
    """Compare cold vs restored histories across the first sliding-window wrap."""
    prompt = [11 + (i*37) % 1009 for i in range(1031)]
    def run(**kw):
        return list(d.generate(prompt, steps=4, stop_ids=(), **kw))
    cold = run()
    d.save_prefix(prompt[:1021])
    for pipeline in (True, False):
        if run(reuse=True, pipeline=pipeline) != cold:
            raise RuntimeError("window wrap changed a restored trajectory")
    print("Restored serial and queued histories match cold across window wrap", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--window-check", action="store_true")
    args = p.parse_args()
    with Decoder(args.model, 1034 if args.window_check else 16) as d:
        result = example(d, args.output, args.model)
        split = result["split"]
        print("First different choice (one-based)", None if split is None else split+1)
        if args.window_check:
            window_check(d)


if __name__ == "__main__":
    main()
