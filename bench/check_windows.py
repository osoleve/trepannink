"""Measure fast prefill drift against fresh reference blocks and cached forks.

Save the reference binary's forced outputs privately, then compare the
candidate on identical inputs. No predicted ID feeds a later decision.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from bench.precision import FORCED, fp64, tv
from bench.prefill import prompt
from bench.sequences import cases
from bench.token_stream import digest
from trepannink.engine import WIDTH, ROW_BYTES
from trepannink.loop import _digest
from trepannink.native import Decoder


def fixtures(model):
    source = cases(model)
    for key in ("count", "prose", "lookup"):
        yield key, source[key][0]
    ids = prompt()
    for n in (31, 32, 33, 63, 64, 65, 127, 128, 129, 511, 512, 513, 1023, 1024, 1025, 2048):
        yield f"pp{n}", ids[:n]
    # Structured nonrandom long fixture independent of the numbered prompts.
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    catalog = "".join(f"Box {n} has {n*7%31} blue tiles and {(n*11)%29} red tiles.\n"
                      for n in range(83))
    yield "tiles", tok.encode(catalog+"How many red tiles are in box 37?",
                              add_special_tokens=False).ids


def collect(d, ids, cached=False, incremental=True):
    d.reset()
    d._prefix = None  # Discard even an exact match from a previous case.
    if cached:
        list(d.generate(ids[:-1] + [(ids[-1]+1) % 31073], steps=1, incremental=True))
    row, = d.generate(ids, steps=1, incremental=incremental)
    if d.cached_tokens != (len(ids)-1 if cached else 0):
        raise ValueError("unexpected prefix length")
    observed = [row.payload]
    for i, token in enumerate(FORCED):
        observed.append(d.step(token, step=i+1)[1])
    return np.frombuffer(b"".join(observed), dtype=np.uint8).reshape(-1, ROW_BYTES)


def compare(a, b):
    if (a.shape != b.shape or a.shape != (len(FORCED)+1, ROW_BYTES)
            or a.dtype != np.uint8 or b.dtype != np.uint8):
        raise ValueError("bad capture")
    def split(z):
        states = fp64(z[:, :6*WIDTH].view('<u2')).reshape(-1, 3, WIDTH)
        logits = z[:, 6*WIDTH:].view('<f4')
        if not np.isfinite(states).all() or not np.isfinite(logits).all():
            raise ValueError("nonfinite capture")
        return states, logits
    x, p = split(a)
    y, q = split(b)
    delta = np.linalg.norm(x-y, axis=2) / np.maximum(np.linalg.norm(x, axis=2), 1e-20)
    diff = np.nonzero(p.argmax(1) != q.argmax(1))[0]
    distances = [tv(i, j) for i, j in zip(p, q)]
    return dict(exact=bool(np.array_equal(a, b)), first_tv=distances[0], max_tv=max(distances),
                mean_tv=float(np.mean(distances)), changed_ids=diff.tolist(),
                max_loop_rel_l2=delta.max(axis=0).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('reference', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--capture', action='store_true', help="write a private reference with the default math")
    mode.add_argument('--exact', action='store_true', help="require byte equality with the default math")
    mode.add_argument('--nvfp4-prefill', action='store_true', help="test the block-scaled prefill path")
    parser.add_argument('--partial-tiles', action='store_true', help="include unaligned tails in wide NVFP4 prefill")
    parser.add_argument('--row-major', action='store_true', help="use the row-major expert layout")
    args = parser.parse_args()
    if (args.partial_tiles or args.row_major) and not args.nvfp4_prefill:
        parser.error("partial tiles and row-major layout require --nvfp4-prefill")
    root = Path(__file__).resolve().parents[1]
    binary = _digest(root/"native/decode/libtrepannink.so")
    data = dict(binary=binary, config=_digest(args.model/"config.json"), forced=digest(FORCED))
    options = {} if args.capture or args.exact else dict(prefill_window=2048, mma_attention=True)
    if args.nvfp4_prefill:
        options["nvfp4_prefill"] = True
        if args.partial_tiles:
            options["partial_tiles"] = True
        if args.row_major:
            options["row_major_experts"] = True
    if not args.capture:
        ref = np.load(args.reference, allow_pickle=False)
        if not all(ref[k].item() == data[k] for k in ("config", "forced")):
            raise ValueError("reference inputs differ")
        print(json.dumps(dict(**data, reference=ref['binary'].item(), steps=len(FORCED)+1,
                              **options)), flush=True)
    with Decoder(args.model, 2304, packing="both", block_prefill=True, release_file_cache=True,
                 head_dtype="float32", **options) as d:
        for name, ids in fixtures(args.model):
            actual = collect(d, ids)
            if args.capture:
                data[name] = actual
                data[name+"_sha"] = digest(ids)
                continue
            if ref[name+"_sha"].item() != digest(ids):
                raise ValueError("reference prompt differs")
            fork = collect(d, ids, cached=True)
            direct = collect(d, ids, incremental=False)
            expected = ref[name]
            result = dict(case=name, length=len(ids), trace=sha256(actual.tobytes()).hexdigest(),
                          fresh=compare(expected, actual), fork=compare(actual, fork),
                          direct=compare(expected, direct), direct_vs_fresh=compare(actual, direct),
                          fork_vs_reference=compare(expected, fork))
            print(json.dumps(result), flush=True)
            if not result['fork']['exact']:
                raise ValueError(f"cached last-token fork diverged on {name}")
            if args.exact and not (result['fresh']['exact'] and result['direct']['exact']):
                raise ValueError(f"default math changed on {name}")
    if not args.capture:
        ref.close()
    if args.capture:
        with args.reference.open('xb') as out:
            np.savez(out, **data)


if __name__ == "__main__":
    main()
