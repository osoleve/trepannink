"""Run one local request. Keep binary rows private and print only a digest."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

from .engine import generate, VOCAB
from .sampling import Settings


def archive(folder, ids, rows, *, provenance=None):
    """Write a bounded stream of self-contained NPZs and a final receipt."""
    import numpy as np

    # Tag the serialized rows as well as the receipt, so records_sha256
    # binds head precision even when both modes choose the same tokens.
    if provenance and provenance.get("backend") == "native":
        if provenance.get("head_dtype") not in ("bfloat16", "float32"):
            raise ValueError("invalid native head dtype")
    elif provenance and "head_dtype" in provenance:
        raise ValueError("head dtype requires a native capture")
    if provenance and "tensor_prefill" in provenance:
        if provenance.get("backend") != "native" or provenance["tensor_prefill"] is not True:
            raise ValueError("invalid tensor prefill provenance")
    if provenance and "nvfp4_prefill" in provenance:
        if not provenance.get("tensor_prefill") or provenance["nvfp4_prefill"] is not True:
            raise ValueError("invalid NVFP4 prefill provenance")
    if provenance and "small_nucleus" in provenance:
        if provenance.get("backend") != "native" or provenance["small_nucleus"] is not True:
            raise ValueError("invalid small-nucleus provenance")
    folder.mkdir(mode=0o700)
    prefix = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids))
    output = hashlib.sha256()
    files = hashlib.sha256()
    count = 0
    output_map = None
    for row in rows:
        if count == 0:
            output_map = row.output_map
            if output_map:
                output_map.write(folder)
        elif row.output_map is not output_map:
            raise ValueError("output vocabulary changed during capture")
        if (row.step != count or row.prefix_sha256 != prefix.hexdigest()
                or row.position != len(ids) + count - 1 or not 0 <= row.token < VOCAB):
            raise ValueError("invalid decision sequence")
        states, logits = row.arrays()
        meta = {k: v for k, v in vars(row).items() if k not in ("payload", "settings", "output_map")}
        if output_map:
            from .output import metadata
            meta.update(metadata())
        meta["settings"] = vars(row.settings)
        if provenance and "head_dtype" in provenance:
            meta["head_dtype"] = provenance["head_dtype"]
            if provenance.get("small_nucleus"):
                meta["small_nucleus"] = True
            if provenance.get("tensor_prefill"):
                meta["tensor_prefill"] = True
                if provenance.get("nvfp4_prefill"):
                    meta["nvfp4_prefill"] = True
        path = folder / f"{count:05d}.npz"
        temp = path.with_suffix(".partial")
        with temp.open("xb") as f:
            np.savez(f, passes_bf16=states, logits=logits, meta=json.dumps(meta, allow_nan=False))
        temp.rename(path)
        if provenance:
            with path.open("rb") as src:
                files.update(hashlib.file_digest(src, "sha256").digest())
        token = struct.pack("<I", row.token)
        prefix.update(token)
        output.update(token)
        count += 1
    if not count:
        raise ValueError("empty generation")
    summary = dict(steps=count, output_sha256=output.hexdigest(), final_prefix_sha256=prefix.hexdigest())
    if output_map:
        summary.update(metadata())
    if provenance:
        summary["source"] = dict(provenance, records_sha256=files.hexdigest())
    with (folder / "complete.partial").open("x", encoding="utf-8") as f:
        json.dump(summary, f)
    (folder / "complete.partial").rename(folder / "complete.json")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help="local checkpoint directory")
    p.add_argument("output", type=Path, help="new private output directory")
    p.add_argument("--ids", type=int, nargs="+", required=True)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=77)
    p.add_argument("--backend", choices=("reference", "native"), default="reference")
    p.add_argument("--readout", choices=("eager", "cuda"))
    p.add_argument("--head-dtype", choices=("float32", "bfloat16"),
                   help="native output head precision (default bfloat16)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pipeline", action="store_true", help="native greedy, three outstanding records")
    mode.add_argument("--lookahead", action="store_true", help="native greedy, verify a repeated suffix in pairs")
    mode.add_argument("--mtp", action="store_true", help="CUDA DSpark proposals verified by native greedy decisions")
    p.add_argument("--ink-8859-1", action="store_true",
                   help="experimental restricted native output head, changes the score axis and sampling")
    p.add_argument("--gpu-sampling", action="store_true", help="CUDA sampler for nonzero temperatures")
    p.add_argument("--small-nucleus", action="store_true", help="try a short list before the full CUDA sort")
    p.add_argument("--block-prefill", action="store_true", help="process up to 32 prompt IDs together, including the first prediction")
    p.add_argument("--tensor-prefill", action="store_true",
                   help="experimental BF16 tensor-core prefill, changes numerical results")
    p.add_argument("--nvfp4-prefill", action="store_true",
                   help="use NVFP4 activations for wide NVFP4 experts with --tensor-prefill")
    p.add_argument("--serial-prefill", action="store_true", help="native baseline, process one prompt ID at a time")
    p.add_argument("--packing", choices=("none", "head", "attention", "both"),
                   help="cache losslessly packed BF16 weights on the native backend")
    p.add_argument("--temperature", type=float, default=0.)
    p.add_argument("--top-p", type=float, default=1.)
    args = p.parse_args()
    if args.ink_8859_1 and (args.backend != "native" or args.mtp):
        p.error("--ink-8859-1 requires the native decoder without MTP")
    if args.head_dtype and args.backend != "native":
        p.error("--head-dtype requires --backend native")
    if args.nvfp4_prefill and not args.tensor_prefill:
        p.error("--nvfp4-prefill requires --tensor-prefill")
    if args.tensor_prefill:
        if args.backend != "native":
            p.error("--tensor-prefill requires --backend native")
        args.block_prefill = True
    capacity = 65536 if args.backend == "native" else 32768
    if args.block_prefill and args.serial_prefill:
        p.error("choose one prefill mode")
    if args.mtp and (args.block_prefill or args.serial_prefill):
        p.error("MTP collects taps during its own serial prefill")
    if args.gpu_sampling and args.temperature == 0:
        p.error("--gpu-sampling requires nonzero temperature")
    if args.small_nucleus and not args.gpu_sampling:
        p.error("--small-nucleus requires --gpu-sampling")
    if (args.output.exists() or not args.output.parent.is_dir() or args.steps < 1
            or len(args.ids)+args.steps > capacity or not all(0 <= t < VOCAB for t in args.ids)):
        p.error(f"expected a new output directory, valid tokens and a request that fits in {capacity} positions")
    settings = Settings(args.temperature, args.top_p)
    from .loop import _digest, _WEIGHTS_BY_CONFIG, load_model
    source = dict(backend=args.backend, requested_steps=args.steps,
                  checkpoint=_WEIGHTS_BY_CONFIG.get(_digest(args.model/"config.json")))
    if args.backend == "native":
        source["head_dtype"] = args.head_dtype or "bfloat16"
        if args.small_nucleus:
            source["small_nucleus"] = True
        if args.tensor_prefill:
            source["tensor_prefill"] = True
            if args.nvfp4_prefill:
                source["nvfp4_prefill"] = True
        if args.readout == "eager" or ((args.pipeline or args.lookahead or args.mtp) and args.temperature):
            p.error("native uses CUDA readout and only greedy generation supports pipeline or lookahead")
        from .native import Decoder
        from contextlib import ExitStack
        with ExitStack() as stack:
            sampler = proposer = None
            if args.gpu_sampling:
                from .gpu_sampling import GpuSampler
                sampler = stack.enter_context(GpuSampler(small_nucleus=args.small_nucleus))
            if args.mtp:
                from .mtp import Proposer
                from .mtp_cuda import GpuProposer
                from .speculative import generate as speculative_generate
                proposer = stack.enter_context(GpuProposer(Proposer(args.model)))
            decoder = stack.enter_context(Decoder(
                args.model, len(args.ids)+args.steps-1, paired_prefill=not args.serial_prefill,
                block_prefill=args.block_prefill, packing=args.packing or "both",
                prefill_window=2048 if args.tensor_prefill else None, mma_attention=args.tensor_prefill,
                nvfp4_prefill=args.nvfp4_prefill,
                head_dtype=source["head_dtype"], ink_8859_1=args.ink_8859_1))
            if proposer is not None:
                rows = speculative_generate(decoder, proposer, args.ids, steps=args.steps, seed=args.seed)
            else:
                rows = decoder.generate(args.ids, steps=args.steps, seed=args.seed, sampler=sampler,
                                        settings=settings, pipeline=args.pipeline, lookahead=args.lookahead)
            print(json.dumps(archive(args.output, args.ids, rows, provenance=source)))
        return
    if (args.pipeline or args.lookahead or args.mtp or args.serial_prefill or args.block_prefill
            or args.gpu_sampling or args.packing):
        p.error("pipeline, lookahead, packing and serial prefill require --backend native")
    from native.transport import Ring

    model = load_model(args.model)
    ring = Ring(2)
    try:
        rows = generate(model, args.ids, request=0, steps=args.steps, seed=args.seed,
                        ring=ring, settings=settings, readout=args.readout or "eager")
        print(json.dumps(archive(args.output, args.ids, rows, provenance=source)))
    finally:
        ring.close()


if __name__ == "__main__":
    main()
