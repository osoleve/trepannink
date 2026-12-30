"""Measure sharing between four streams with matched lengths and sampler draws.

Use serial route taps as the oracle, then check every payload against the
four-lane decoder. Only aggregate route counts and digests leave the probe.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter_ns

from bench.last_note import check, digest
from trepannink.engine import VOCAB
from trepannink.sampling import Settings


CASES = ((0, 16), (1, 7), (2, 5), (3, 4))
STEPS = 320


def counts(routes):
    import numpy as np
    # steps x physical slots x layer visits x choices
    check(routes.shape[1:] == (4, 48, 8) and len(routes) and
          ((routes >= 0) & (routes < 128)).all() and (np.diff(routes, axis=-1) > 0).all(),
          "bad expert groups")
    ids = np.sort(routes.transpose(0, 2, 1, 3).reshape(-1, 48, 32), axis=2)
    groups = 1 + (np.diff(ids, axis=-1) != 0).sum(axis=2)
    # Matrix payloads plus stored block scales. Exclude scalar scales,
    # routing, activations and output. This is logical traffic before caches.
    cells = 2304 * (2304+1152)
    sizes = np.array([cells*9//16]*44+[cells*33//32]*4, dtype=np.int64)
    return dict(histogram=np.bincount(groups.ravel(), minlength=33).tolist(),
                experts_per_visit=float(groups.mean()),
                weight_bytes_per_step=float((groups @ sizes).mean()))


def sampled(payload, rng, sampler):
    import numpy as np
    scores = np.frombuffer(payload, "<f4", count=VOCAB, offset=len(payload)-VOCAB*4)
    return sampler(scores, rng.random(), Settings())[0]


def serial(decoder, sampler, jobs):
    import numpy as np
    from trepannink.native import ROUTE
    routes = np.empty((STEPS, 4, 48, 8), dtype=np.int32)
    observed = np.empty(48, dtype=ROUTE)
    hashes = []
    for i, (ids, seed) in enumerate(jobs):
        h = sha256()
        decoder.reset()
        decoder._prefill(ids[:-1])
        token = ids[-1]
        rng = Random(seed)
        for j in range(STEPS):
            _, payload, _ = decoder.step(token, routes=observed)
            h.update(payload)
            token = sampled(payload, rng, sampler)
            routes[j, i] = observed["id"]
        hashes.append(h.hexdigest())
    return dict(counts(routes), payload_sha256=hashes)


def grouped(lanes, sampler, jobs, base):
    rng = [Random(seed) for _, seed in jobs]
    hashes = [sha256() for _ in jobs]
    tokens = [ids[-1] for ids, _ in jobs]
    for i, (ids, _) in enumerate(jobs):
        lanes.reset(i)
        lanes.prefill(i, ids[:-1], base+i)
        lanes.checkpoint(i)
    times = []
    for j in range(STEPS):
        inputs = {i: (t, base+i, j, True) for i, t in enumerate(tokens)}
        start = perf_counter_ns()
        values = lanes.step(inputs)
        times.append(perf_counter_ns()-start)
        for i in range(4):
            _, payload = values[i]
            hashes[i].update(payload)
            tokens[i] = sampled(payload, rng[i], sampler)
    return [h.hexdigest() for h in hashes], mean(times[5:305])/1e6


def run(model, fixture):
    from trepannink.gpu_sampling import GpuSampler
    from trepannink.lanes import Lanes
    from trepannink.loop import _digest
    from trepannink.native import Decoder
    from trepannink.serve import RELEASE
    check(_digest(model/"config.json") == RELEASE, "release checkpoint only")
    queue = json.loads(fixture.read_bytes())
    calls = [queue[i]["calls"][j] for i, j in CASES]
    check(all(c["count"] >= STEPS for c in calls), "short example")
    real = [(c["ids"], c["seed"]) for c in calls]
    gen = Random(7831)
    random = [([gen.randrange(110000) for _ in ids], seed) for ids, seed in real]
    inputs = dict(recorded=real, random_ids=random)
    with (Decoder(model, 8448, block_prefill=True, release_file_cache=True, head_dtype="float32",
                  prefill_window=2048, mma_attention=True, nvfp4_prefill=True,
                  row_major_experts=True) as d, GpuSampler() as sampler):
        report = {}
        for label, jobs in inputs.items():
            report[label] = serial(d, sampler, jobs)
            report[label]["step_ms"] = []
            print(label, "serial complete", flush=True)
        d.reset()
        lanes = Lanes(d, 4)
        for i, label in enumerate(("recorded", "random_ids", "random_ids", "recorded")):
            hashes, ms = grouped(lanes, sampler, inputs[label], 4*i)
            check(hashes == report[label]["payload_sha256"], "serial and grouped traces differ")
            report[label]["step_ms"].append(ms)
            print(label, ms, flush=True)
    return dict(fixture=digest(queue), cases=CASES, lengths=[len(ids) for ids, _ in real],
                steps=STEPS, results=report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = run(args.model, args.fixture)
    with args.out.open("x") as f:
        print(json.dumps(data, indent=2), file=f)
