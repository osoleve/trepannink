"""Compare native strategies on the same GB10, rejecting any changed trace.

Run on the isolated host with tokenizers, NumPy and the pinned checkpoint.
No generated token IDs or activations are printed.
"""
import argparse
import hashlib
from pathlib import Path
from statistics import median
import time

from trepannink.native import Decoder

PROSE = ("Field notebook, Monday. The fox kept returning to the same spot by the railway bridge. "
         "I went back with a camera the next morning and found")
TASK = ("You are helping catalogue a library. We have an old postcard with a faded street name, "
        "a photograph of a stone arch and a receipt dated July 1907. Explain how you would "
        "establish where the card was sent from and what evidence would change your mind.\n")


def cases(root):
    from tokenizers import Tokenizer
    codec = Tokenizer.from_file(str(root/"tokenizer.json"))
    def ids(text):
        return codec.encode(text, add_special_tokens=False).ids
    return [
        ("short", [11,22,33], 8, False),
        ("repeat", [11,22,33], 64, False),
        ("repeat-long", [11,22,33], 256, False),
        ("notebook", ids(PROSE), 64, False),
        ("library", ids(TASK), 64, True),
    ]


def measure(d, prompt, n, warm, options):
    start = time.perf_counter()
    digest = hashlib.sha256()
    count = 0
    for row in d.generate(prompt, steps=n, reuse=warm, stop_ids=(), **options):
        if row.step != count or row.position != len(prompt)+count-1:
            raise RuntimeError("misordered trace")
        digest.update(row.payload)
        digest.update(row.token.to_bytes(4, "little"))
        count += 1
    elapsed = time.perf_counter()-start
    if count != n:
        raise RuntimeError("incomplete trace")
    return digest.hexdigest(), elapsed


def separate(base_factory, fast_factory, workloads, repeats=3):
    """One engine resident at a time. Hold only per-case digests between arms."""
    expected = {}
    for factory, modes in ((base_factory, (("baseline", dict(pipeline=True)),)),
                           (fast_factory, (("queued", dict(pipeline=True)),
                                           ("lookup", dict(lookahead=True))))):
        with factory() as decoder:
            for name, prompt, n, warm in workloads:
                if warm:
                    decoder.save_prefix(prompt[:-1])
                print("case", name, len(prompt), "prompt IDs,", n, "generated, warm", warm, flush=True)
                for label, options in modes:
                    samples = []
                    for r in range(repeats+1):
                        digest, elapsed = measure(decoder, prompt, n, warm, options)
                        if expected.setdefault(name, digest) != digest:
                            raise RuntimeError(f"trace mismatch on {name}, arm {label}, round {r}")
                        if r:
                            samples.append(elapsed)
                    print(label, "seconds", [round(s,6) for s in samples], "tokens/s",
                          round(n/median(samples),3), digest, flush=True)


def compare(base, fast, workloads, repeats=3):
    arms = [(base, dict(pipeline=True)), (fast, dict(pipeline=True)), (fast, dict(lookahead=True))]
    for name, prompt, n, warm in workloads:
        if warm:
            for d in (base, fast):
                d.save_prefix(prompt[:-1])
        print("case", name, len(prompt), "prompt IDs,", n, "generated, warm", warm, flush=True)
        times = [[], [], []]
        expected = None
        for r in range(repeats+1):
            # Rotate first/middle/last in each three-round block after warm-up.
            order = (0, 1, 2) if r == 0 else tuple((i+r-1) % 3 for i in range(3))
            for j in order:
                d, options = arms[j]
                digest, elapsed = measure(d, prompt, n, warm, options)
                if expected is not None and digest != expected:
                    raise RuntimeError(f"trace mismatch on {name}, arm {j}, round {r}")
                expected = digest
                if r:
                    times[j].append(elapsed)
        print("verified", expected)
        for label, samples in zip(("baseline", "queued", "lookup"), times):
            print(label, "seconds", [round(s,6) for s in samples],
                  "tokens/s", round(n/median(samples),3), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--co-resident", action="store_true",
                   help="keep both models loaded and rotate request order (uses more memory)")
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    def baseline():
        return Decoder(args.model, 320, packing="none", paired_prefill=False)

    def candidate():
        return Decoder(args.model, 320)

    workloads = cases(args.model)
    if args.co_resident:
        with baseline() as base, candidate() as fast:
            compare(base, fast, workloads, args.repeats)
    else:
        separate(baseline, candidate, workloads, args.repeats)


if __name__ == "__main__":
    main()
