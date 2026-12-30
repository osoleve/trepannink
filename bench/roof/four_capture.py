"""Freeze expert inputs and reference outputs from four Last Note streams locally."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random

import numpy as np

from bench.four_routes import CASES, STEPS, sampled
from bench.last_note import check, digest
from trepannink.gpu_sampling import GpuSampler
from trepannink.loop import _digest
from trepannink.native import Decoder, ROUTE
from trepannink.serve import RELEASE


def capture(model, fixture, out):
    check(_digest(model/"config.json") == RELEASE, "release checkpoint only")
    queue = json.loads(fixture.read_bytes())
    reference = Path(__file__).parents[1]/"results/four-fork-routes.json"
    report = json.loads(reference.read_bytes())
    check(report["fixture"] == digest(queue), "wrong fixture")
    # Select one prediction every eight steps. The full trajectory is
    # still sampled and hashed, including all three loop endpoints.
    steps = list(range(5, STEPS, 8))
    xy = np.empty((len(steps), 48, 2, 4, 2304), np.uint16)
    ids = np.empty((len(steps), 48, 4, 8), np.int32)
    with (Decoder(model, 8448, block_prefill=True, release_file_cache=True, head_dtype="float32",
                  prefill_window=2048, mma_attention=True, nvfp4_prefill=True,
                  row_major_experts=True) as d, GpuSampler() as sampler):
        for i, (case, call) in enumerate(CASES):
            job = queue[case]["calls"][call]
            prompt = job["ids"]
            rng = Random(job["seed"])
            h = sha256()
            d.reset()
            d._prefill(prompt[:-1])
            token = prompt[-1]
            for j in range(STEPS):
                tap = j in steps
                routes = np.empty(48, dtype=ROUTE) if tap else None
                _, payload, states = d.step(token, debug=tap, routes=routes)
                h.update(payload)
                token = sampled(payload, rng, sampler)
                if tap:
                    k = steps.index(j)
                    xy[k, :, 0, i] = states[5:337:7]
                    xy[k, :, 1, i] = states[6:337:7]
                    ids[k, :, i] = routes["id"]
            check(h.hexdigest() == report["results"]["recorded"]["payload_sha256"][i],
                  "different sampled stream")
            print("stream verified", i, flush=True)
    with out.open("xb") as f:
        np.savez(f, xy=xy, ids=ids, steps=steps, fixture=report["fixture"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("model", "fixture", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    capture(args.model, args.fixture, args.out)
