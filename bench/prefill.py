"""GB10 native prompt-only timing. Fresh sequence, resident weights, no head in the timed region."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

from bench.token_stream import digest
from trepannink.loop import _digest
from trepannink.native import Decoder


def prompt():
    # Synthetic, fixed and diverse token IDs. Both lengths use the same prefix.
    return [11 + (i*457 + 101*(i//31)) % 31073 for i in range(2048)]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--window", type=int, choices=(32, 64, 128, 256, 512, 1024, 2048),
                        help="tensor-core experts with up to this many consecutive rows")
    parser.add_argument("--mma-attention", action="store_true")
    parser.add_argument("--nvfp4-prefill", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("need a positive repeat count")
    root = Path(__file__).resolve().parents[1]
    ids = prompt()
    print(json.dumps(dict(binary=_digest(root/"native/decode/libtrepannink.so"), repeats=args.repeats,
                          window=args.window, mma_attention=args.mma_attention,
                          nvfp4_prefill=args.nvfp4_prefill,
                          capacity=2049, model_config=_digest(args.model/"config.json"))), flush=True)
    with Decoder(args.model, 2049, packing="both", block_prefill=True, release_file_cache=True,
                 prefill_window=args.window, mma_attention=args.mma_attention,
                 nvfp4_prefill=args.nvfp4_prefill,
                 head_dtype="float32") as d:
        hashes = {}
        for trial in range(-1, args.repeats):
            for n in ((1024, 2048) if trial % 2 == 0 else (2048, 1024)):
                d.reset()
                prefix = ids[:n]
                start = perf_counter_ns()
                d._prefill(prefix)  # ink_prefill synchronizes the stream before returning
                elapsed = perf_counter_ns()-start
                token, payload, _ = d.step(11)
                check = sha256(payload).hexdigest()
                if hashes.setdefault(n, (token, check)) != (token, check):
                    raise ValueError("unstable next decision")
                print(json.dumps(dict(repeat=trial, length=n, ns=elapsed, prompt=digest(prefix),
                                      probe=token, trace=check)), flush=True)


if __name__ == "__main__":
    main()
