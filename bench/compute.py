"""Measure expert compute inside complete production prefill graphs using Nsight Systems."""
import argparse
import ctypes
import json
from pathlib import Path
import sqlite3
from statistics import median

from bench.prefill import prompt
from bench.token_stream import digest
from trepannink.loop import _digest

# Run the shorter graph first in even pairs. Capture starts after both warmups.
SCHEDULE = (1024, 2048, 2048, 1024) * 3
PROJECTIONS = ("scaled4", "tiled")
STAGES = ("tensor_route", "select_experts", "tile_slots", "quantize4", *PROJECTIONS, "combine")


def profile(model, meta):
    from trepannink.native import Decoder
    rt = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so")
    ids = prompt()
    with Decoder(model, 2049, packing="both", block_prefill=True, prefill_window=2048,
                 mma_attention=True, nvfp4_prefill=True, release_file_cache=True,
                 head_dtype="float32") as d:
        for n in (1024, 2048):
            d.reset()
            d._prefill(ids[:n])
        if rt.cudaProfilerStart():
            raise RuntimeError("could not start profiler")
        for n in SCHEDULE:
            d.reset()
            d._prefill(ids[:n])
        if rt.cudaProfilerStop():
            raise RuntimeError("could not stop profiler")
    binary = Path(__file__).resolve().parents[1] / "native/decode/libtrepannink.so"
    with meta.open("x") as f:
        json.dump(dict(binary=_digest(binary), model_config=_digest(model/"config.json"),
                       prompts={n: digest(ids[:n]) for n in set(SCHEDULE)},
                       schedule=SCHEDULE, nvfp4_prefill=True), f)


def measure(kernels, schedule):
    """Reject missing calls and verify each layer's expected projection types."""
    rows = []
    stream = iter((k, t) for k, t in kernels if k in STAGES)
    for n in schedule:
        ns = dict.fromkeys(STAGES, 0)
        for visit in range(48):
            ops = ["tensor_route", "select_experts", "tile_slots"]
            if visit < 44:
                ops += ["quantize4", "scaled4"] * 2
            else:
                ops += ["tiled"] * 2
            for want in ops + ["combine"]:
                got, duration = next(stream, (None, 0))
                if got != want or duration <= 0:
                    raise ValueError(f"at visit {visit} expected {want}, got {got} ({duration} ns)")
                ns[want] += duration
        # Count multiply-adds only on real rows. Up includes the gate epilogue.
        useful = 2 * 2304 * (2304 + 1152) * 8 * n * 48
        rows.append(dict(length=n, ns=ns, useful_flops=useful,
                         projection_tflops=useful / sum(ns[k] for k in PROJECTIONS) / 1000,
                         expert_tflops=useful / sum(ns.values()) / 1000))
    if next(stream, None) is not None:
        raise ValueError("unexpected extra expert calls")
    return rows


def reduce(database, meta, out):
    data = json.loads(meta.read_text())
    if tuple(data["schedule"]) != SCHEDULE:
        raise ValueError("unexpected graph order")
    with sqlite3.connect(database.resolve().as_uri()+"?mode=ro", uri=True) as db:
        data["trials"] = measure(db.execute("""
            SELECT s.value, k.end-k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName ORDER BY k.start
        """), SCHEDULE)
    for n in sorted(set(SCHEDULE)):
        rows = [r for r in data["trials"] if r["length"] == n]
        print(n, "ms", {k: round(median(r["ns"][k] for r in rows)/1e6, 2) for k in STAGES})
        print(n, "projection TFLOP/s", median(r["projection_tflops"] for r in rows),
              "all expert kernels", median(r["expert_tflops"] for r in rows))
    with out.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="model directory, or exported SQLite with --report")
    p.add_argument("meta", type=Path)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report:
        reduce(args.source, args.meta, args.report)
    else:
        profile(args.source, args.meta)
