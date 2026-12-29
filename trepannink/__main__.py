"""Run one local request. Keep binary rows private and print only a digest."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

from .engine import generate, VOCAB
from .sampling import Settings


def archive(folder, ids, rows):
    """Write a bounded stream of self-contained NPZs and a final receipt."""
    import numpy as np

    folder.mkdir(mode=0o700)
    prefix = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids))
    output = hashlib.sha256()
    count = 0
    for row in rows:
        if (row.step != count or row.prefix_sha256 != prefix.hexdigest()
                or row.position != len(ids) + count - 1 or not 0 <= row.token < VOCAB):
            raise ValueError("invalid decision sequence")
        states, logits = row.arrays()
        meta = {k: v for k, v in vars(row).items() if k not in ("payload", "settings")}
        meta["settings"] = vars(row.settings)
        path = folder / f"{count:05d}.npz"
        temp = path.with_suffix(".partial")
        with temp.open("xb") as f:
            np.savez(f, passes_bf16=states, logits=logits, meta=json.dumps(meta, allow_nan=False))
        temp.rename(path)
        token = struct.pack("<I", row.token)
        prefix.update(token)
        output.update(token)
        count += 1
    if not count:
        raise ValueError("empty generation")
    summary = dict(steps=count, output_sha256=output.hexdigest(), final_prefix_sha256=prefix.hexdigest())
    with (folder / "complete.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help="local checkpoint directory")
    p.add_argument("output", type=Path, help="new private output directory")
    p.add_argument("--ids", type=int, nargs="+", required=True)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=77)
    p.add_argument("--readout", choices=("eager", "cuda"), default="eager")
    p.add_argument("--temperature", type=float, default=0.)
    p.add_argument("--top-p", type=float, default=1.)
    args = p.parse_args()
    if (args.output.exists() or not args.output.parent.is_dir() or args.steps < 1
            or len(args.ids)+args.steps > 32768 or not all(0 <= t < VOCAB for t in args.ids)):
        p.error("expected a new output directory, valid tokens and a request that fits in 32768 positions")
    settings = Settings(args.temperature, args.top_p)
    from native.transport import Ring
    from .loop import load_model

    model = load_model(args.model)
    ring = Ring(2)
    try:
        rows = generate(model, args.ids, request=0, steps=args.steps, seed=args.seed,
                        ring=ring, settings=settings, readout=args.readout)
        print(json.dumps(archive(args.output, args.ids, rows)))
    finally:
        ring.close()


if __name__ == "__main__":
    main()
