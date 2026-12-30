"""Exploratory one-ID cold latency by prompt length on one GB10."""
from argparse import ArgumentParser
from hashlib import sha256
from http.server import HTTPServer
import json
import os
from pathlib import Path
from random import Random
import secrets
from threading import Thread

from bench.prefill import prompt
from bench.matched import counters, need, stream
from bench.sequences import cases
from bench.token_stream import digest, handler, packed
from trepannink.engine import ROW_BYTES
from trepannink.loop import _digest
from trepannink.native import Decoder
from trepannink.serve import RELEASE


def prefixes(inputs):
    # Cross the first two attention tile boundaries on identical source texts.
    for source in ("count", "prose"):
        ids, continuation = inputs[source]
        for length in (1, 2, 4, 6, 8, 9, 11, 14, 16, 17, 18, 24, 32):
            tokens = (ids + continuation)[:length]
            if len(tokens) == length:
                yield source, tokens


def notes(tok):
    """Six additional synthetic notebooks, fixed after tuning on prompt()."""
    rng = Random(31987)
    sites = ["Pier Nine", "Gannet Hill", "North Jetty", "Willow Pond", "Rail Bridge", "Quarry"]
    species = ["night heron", "black tern", "swallow", "sandpiper", "raven", "wood duck",
               "belted kingfisher", "long-tailed duck", "snowy egret", "loon", "plover"]
    weather = ["fog lifted at noon", "steady rain", "wind from the west", "flat calm",
               "cold front overnight", "hail for ten minutes", "morning frost", "sunny and warm"]
    actions = ["checked the count twice", "left the field scope in the truck",
               "got a clear recording", "lost sight of them in the reeds",
               "need to ask the afternoon crew to confirm", "saw them from the footpath"]
    for j, site in enumerate(sites):
        text = f"# Field book {j+1} / {site}\n"
        for day in range(1, 100):
            bird, other = rng.sample(species, 2)
            text += (f"\nDay {day} at {rng.randrange(5, 19):02d}:{rng.randrange(60):02d}. "
                     f"{rng.choice(weather).capitalize()}.\n"
                     f"- {bird}, {rng.randint(1, 90)} seen. I {rng.choice(actions)}.\n"
                     f"- {other}, {rng.randint(1, 30)} seen near {rng.choice(sites)}.\n")
        ids = tok.encode(text, add_special_tokens=False).ids
        need(len(ids) >= 2048, "short notebook")
        for n in (1024, 2048):
            yield f"notebook-{j+1}", ids[:n]

def measure(args, native_port, prompts, results):
    checksums = {}
    rng = Random(77)
    for trial in range(-1, args.repeats):
        order = list(enumerate(prompts))
        rng.shuffle(order)
        for index, (source, ids) in order:
            ports = [("vllm", args.port), ("candidate", native_port)]
            if (trial + index) % 2:
                ports.reverse()
            row = dict(source=source, length=len(ids), repeat=trial, first=ports[0][0])
            for arm, port in ports:
                before = counters(port) if arm == "vllm" else None
                _, output, receipt, start, first, _ = stream(port, ids, 1, secrets.token_hex(16))
                if arm == "vllm":
                    after = counters(port)
                    need(receipt is None and after == (before[0]+len(ids), before[1]),
                         "unexpected cache or concurrent traffic")
                else:
                    need(receipt and receipt["cached"] == 0 and receipt["records"] == 1
                         and receipt["bytes"] == ROW_BYTES+4, "unexpected candidate trace")
                    data = (args.out / f"{receipt['request']:04d}.bin").read_bytes()
                    checksum = sha256(data).hexdigest()
                    need(len(data) == ROW_BYTES+4 and data[-4:] == packed(output)
                         and checksums.setdefault(index, checksum) == checksum == receipt["sha256"],
                         "invalid or unstable trace")
                    row["trace_sha256"] = checksum
                row[arm] = dict(token=output[0], ns=first-start)
            # Keep all mismatched predictions. We are measuring first-ID latency
            # here, not qualifying an exact continuation for the matched scorer.
            if trial >= 0:
                print(json.dumps(row), file=results, flush=True)
        print("completed", trial, flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--baseline-build", required=True)
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--tensor-prefill", action="store_true")
    p.add_argument("--nvfp4-prefill", action="store_true", help="use block-scaled NVFP4 for wide NVFP4 experts")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--notes", action="store_true", help="six synthetic field notebooks at both lengths")
    group.add_argument("--long", action="store_true",
                   help="run the two long prefill prompts with an empty prefix cache")
    args = p.parse_args()
    if args.nvfp4_prefill and not args.tensor_prefill:
        p.error("--nvfp4-prefill needs --tensor-prefill")
    need(args.repeats > 0 and args.repeats % 2 == 0, "use a positive even number of pairs")
    os.umask(0o077)
    from tokenizers import Tokenizer
    need(_digest(args.model/"config.json") == RELEASE, "expected release")
    args.out.mkdir(mode=0o700)
    tok = Tokenizer.from_file(str(args.model/"tokenizer.json"))
    tok.encode_special_tokens = True
    if args.long:
        prompts = [("prefill", prompt()[:n]) for n in (1024, 2048)]
    elif args.notes:
        prompts = list(notes(tok))
    else:
        prompts = list(prefixes(cases(args.model)))
    root = Path(__file__).resolve().parents[1]
    with Decoder(args.model, 2049 if args.long or args.notes else 512, packing="both", block_prefill=True,
                 prefill_window=2048 if args.tensor_prefill else None, mma_attention=args.tensor_prefill,
                 nvfp4_prefill=args.nvfp4_prefill,
                 release_file_cache=True, head_dtype="float32") as d:
        with (args.out/"sweep.jsonl").open("x") as results:
            plan = dict(schema="cold-first-id-v1", repeats=args.repeats,
                        tensor_prefill=args.tensor_prefill,
                        nvfp4_prefill=args.nvfp4_prefill,
                        candidate_build=_digest(root/"native/decode/libtrepannink.so"),
                        vllm_build=args.baseline_build, tokenizer=_digest(args.model/"tokenizer.json"),
                        prompts=[dict(source=k, length=len(ids), sha256=digest(ids)) for k, ids in prompts])
            print(json.dumps(plan), file=results, flush=True)
            with HTTPServer(("127.0.0.1", 0), handler(d, tok, args.out)) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    measure(args, server.server_port, prompts, results)
                finally:
                    server.shutdown()
                    thread.join()


if __name__ == "__main__":
    main()
