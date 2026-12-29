"""Attribute time within the measured prompts using the native device markers."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from bench.prefill import prompt
from bench.sequences import cases
from bench.token_stream import digest
from trepannink.native import Decoder


def stages(d):
    t = d.timings()  # microseconds, including marker overhead
    pre, attn, mid, experts, post = t["layers"].sum(axis=0)
    return dict(embedding=t["embedding"], pre=pre, attention=attn, mid=mid,
                experts=experts, post=post, final=t["final"], head=t["head"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    count, answer = cases(args.model)["count"]
    ids = prompt()
    with Decoder(args.model, 2049, packing="both", profile=True, block_prefill=True,
                 release_file_cache=True, head_dtype="float32") as d:
        print(json.dumps(dict(units="us", capacity=2049, count=digest(count), prefill=digest(ids))))
        for i in range(-1, 7):
            decision, = d.generate(count, steps=1, pipeline=True)
            if decision.token != answer[0]:
                raise ValueError("unexpected counting decision")
            if i >= 0:
                print(json.dumps(dict(case="count", repeat=i, stages=stages(d))))
        d.reset()
        d._prefill(ids[:32])
        d.reset()
        for end in range(32, len(ids)+1, 32):
            d._prefill(ids[end-32:end])
            print(json.dumps(dict(case="prefill", end=end, stages=stages(d))))
        token, payload, _ = d.step(11)
        print(json.dumps(dict(probe=token, trace=sha256(payload).hexdigest())))


if __name__ == "__main__":
    main()
