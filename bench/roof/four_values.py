"""Four release prompts per length, full observations, CUDA graph per variant."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns

from bench.last_note import check, digest
from bench.roof.four_attention import WARM, window
from trepannink.gpu_sampling import GpuSampler
from trepannink.lanes import Lanes
from trepannink.loop import _digest
from trepannink.native import Decoder
from trepannink.serve import RELEASE

CASES = {
    "short": ((0, 0), (2, 0), (4, 0), (6, 0)),
    "long": ((0, 13), (1, 10), (6, 13), (11, 9)),
}
MODES = {"base": 1, "alias": 1, "group": 2, "stripe": 3, "two": 4, "four": 5, "unroll": 6}


def schedule(candidates, pairs):
    """Rotate the pairs and alternate who goes first for each candidate."""
    for i in range(pairs):
        for j, name in enumerate(candidates[i % len(candidates):]+candidates[:i % len(candidates)]):
            arms = ("base", name) if (i+candidates.index(name)) % 2 == 0 else (name, "base")
            yield i, j, arms


def verify_files(folder, base, trial):
    for i, h in enumerate(trial["trace"]):
        check(sha256((Path(folder)/f"{base+i:04d}.bin").read_bytes()).hexdigest() == h,
              "direct write differs from reader")


def run(args):
    os.umask(0o077)
    check(_digest(args.model/"config.json") == RELEASE, "release checkpoint only")
    fixture = json.loads(args.fixture.read_bytes())
    steps = args.steps+WARM
    check(5 < steps <= 55 and args.pairs > 0, "invalid window")
    check(args.advance_long == 0 or args.advance_long > WARM, "invalid offset")
    check(len(set(args.variants)) == len(args.variants) and "base" not in args.variants, "bad comparison")
    with (args.out.open("x") as out,
          Decoder(args.model, 8448, profile=args.profile, block_prefill=True, release_file_cache=True,
                  head_dtype="float32", prefill_window=2048, mma_attention=True, nvfp4_prefill=True,
                  row_major_experts=True, compact_decode=True, partial_tiles=True) as d,
          GpuSampler() as sampler, ThreadPoolExecutor(4) as pool):
        lib = d.lib
        ptr = C.c_void_p
        lib.bench_choose_attention.argtypes = [ptr, ptr]
        lib.bench_value_mode.argtypes = [C.c_int]
        lib.bench_value_mode.restype = None
        lib.bench_four_times.argtypes = [ptr, ptr]
        lib.bench_value_times.argtypes = [ptr]
        print(json.dumps(dict(fixture=digest(fixture), build=_digest(Path(lib._name)), steps=args.steps,
                              warm=WARM, pairs=args.pairs, variants=args.variants, profile=args.profile,
                              compact_decode=True, partial_tiles=True, direct_trace=True)), file=out, flush=True)
        lanes = Lanes(d, 4)
        base = 0
        for label in args.lengths:
            calls = [fixture[i]["calls"][j] for i, j in CASES[label]]
            inputs = [(c["ids"], c["seed"]) for c in calls]
            advance = args.advance_long if label == "long" else 0
            check(all(c["count"] >= steps+advance for c in calls), "request shorter than the probe")
            sizes = [len(ids) for ids, _ in inputs]
            for i, (ids, _) in enumerate(inputs):
                lanes.reset(i)
                lanes.prefill(i, ids[:-1], base+i)
                lanes.checkpoint(i)

            states = None
            if advance:
                base += 4
                lib.bench_value_mode(MODES["base"])
                check(lib.bench_choose_attention(d.handle, None) == 0, "failed to reset graph")
                with TemporaryDirectory(dir=args.out.parent) as tmp:
                    prefix, inputs, states = window(lanes, sampler, pool, None, d.handle, inputs, None,
                                                    Path(tmp), base, True, block=advance)
                    verify_files(tmp, base, prefix)
                for i, (ids, _) in enumerate(inputs):
                    check(lanes.prefix(i) == tuple(ids[:-1]), "bad continuation")
                    lanes.checkpoint(i)

            reference = None
            for pair, index, arms in schedule(args.variants, args.pairs):
                for which, name in enumerate(arms):
                    base += 4
                    lib.bench_value_mode((-1 if args.profile else 1)*MODES[name])
                    check(lib.bench_choose_attention(d.handle, None) == 0, "failed to reset graph")
                    values = (C.c_uint64*(48*3))()
                    costs = [0, 0, 0]

                    def read(handle, marks):
                        check(lib.bench_value_times(values) == 0, "read value markers")
                        for k in range(48):
                            a, b, c = values[3*k:3*k+3]
                            check(0 < a < b < c, "invalid value markers")
                            costs[2] += b-a
                            costs[int(k % 6 == 5)] += (c-b)-(b-a)
                        return lib.bench_four_times(handle, marks)

                    with TemporaryDirectory(dir=args.out.parent) as tmp:
                        start = monotonic_ns()
                        trial, _, _ = window(lanes, sampler, pool, read if args.profile else None,
                                             d.handle, inputs, states, Path(tmp), base, True, block=steps)
                        end = monotonic_ns()
                        verify_files(tmp, base, trial)
                    if reference is None:
                        check(MODES[name] == 1, "first window must use the reference kernel")
                        reference = trial["trace"]
                    check(reference == trial["trace"], f"changed observation in {name} on {label}")
                    trial.update(length=label, sizes=sizes, pair=pair, index=index, order=which, arm=name,
                                 start=start, end=end, mix_ns=costs if args.profile else None)
                    if advance:
                        trial["advance"] = advance
                    print(json.dumps(trial), file=out, flush=True)
                    print(label, pair, name, *(round(x/args.steps/1e6, 4) for x in
                          (sum(costs[:2]), trial["attention_ns"], trial["lane_ns"], trial["wall_ns"])), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for field in ("model", "fixture", "out"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--profile", action="store_true")
    cli.add_argument("--steps", type=int, default=24)
    cli.add_argument("--pairs", type=int, default=2)
    cli.add_argument("--advance-long", type=int, default=0)
    cli.add_argument("--lengths", nargs="+", choices=CASES, default=["short", "long"])
    cli.add_argument("--variants", nargs="+", choices=MODES, default=list(MODES)[1:])
    run(cli.parse_args())
