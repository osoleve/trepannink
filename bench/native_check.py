"""Private same-prefix and component replay using only the native engine and NumPy."""
import hashlib
import sys
import argparse
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from trepannink.native import Decoder, ROUTE, route_margins
from trepannink.sampling import Settings

ORDER = list(range(6)) + 3*list(range(6,18)) + list(range(18,24))
STAGES = ("q", "k", "v", "attention", "mlp_in", "moe", "out")


def fp32(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def probabilities(x):
    if not np.isfinite(x).all():
        raise ValueError("nonfinite scores")
    x = x.astype(np.float64)
    p = np.exp(x - x.max())
    return p / p.sum()


def metrics(ref, scores):
    p, q = probabilities(ref), probabilities(scores)
    return np.abs(p-q).sum()/2, p.max()-p[np.argmax(scores)]


def replay(d, fixture, local):
    d.reset()
    states = fixture["states"].view("<u2")
    errors, ids, stats, hashes = [], [], [], []
    routing = np.empty((len(states), 48), ROUTE)
    for i, token in enumerate(fixture["tokens"]):
        chosen, buf, debug = d.step(int(token), step=i, debug=True,
                                    reference=states[i] if local else None, routes=routing[i])
        hashes.append(hashlib.sha256(buf).digest())
        scores = np.frombuffer(buf, "<f4", offset=3*2304*2)
        if not local and buf[:13824] != debug[[126,210,294]].tobytes():
            raise RuntimeError("wrong loop endpoint")
        actual, target = fp32(debug), fp32(states[i])
        if not np.isfinite(actual).all():
            raise RuntimeError("invalid internal state")
        err = np.linalg.norm(actual-target, axis=1) / np.maximum(np.linalg.norm(target, axis=1), 1e-8)
        errors.append(err)
        ids.append(chosen)
        stats.append([*metrics(fixture["scores"][i], scores),
                      *metrics(fixture["full_scores"][i], scores)])
    matrix = np.array(errors)
    stages = matrix[:,1:-1].reshape(len(ids),48,7)
    print("Isolated" if local else "Sequential", ids,
          "max TV and regret vs cached then full", np.max(stats,axis=0).round(7).tolist())
    print("Embedding/final worst", matrix[:,[0,-1]].max(axis=0).round(7).tolist())
    for k, name in enumerate(STAGES):
        vals = stages[:,:,k]
        i, j = map(int, np.unravel_index(vals.argmax(),vals.shape))
        print(name, "median/max", round(float(np.median(vals)),6), round(float(vals[i,j]),6),
              "at step", i, "visit", j, "layer", ORDER[j])
    print("Median final hidden error", float(np.median(matrix[:,-1])), flush=True)
    if not local:
        d.reset()
        for i, token in enumerate(fixture["tokens"]):
            chosen, buf, _ = d.step(int(token), step=i)
            if ids[i] != chosen or hashlib.sha256(buf).digest() != hashes[i]:
                raise RuntimeError("route observation changed the decision trace")
    return routing


def compare_routes(anchored, sequential):
    different = (anchored["id"] != sequential["id"]).any(axis=2)
    gaps = np.stack([route_margins(r) for r in anchored])
    print("Different expert sets vs reference inputs", int(different.sum()), "of", different.size)
    if different.any():
        i, j = np.argwhere(different)[0]
        print("First switch at prefix length, visit, layer", i+1, j, ORDER[j])
        print("Median anchored 8/9 gap at switches", float(np.median(gaps[different])))
    if not different.all():
        print("Median anchored 8/9 gap elsewhere", float(np.median(gaps[~different])), flush=True)


def paired_check(d, wrap=False):
    """Force a miss, a hit and a miss on the same evolving target state."""
    prompt = [11, 22, 33, 11, 22, 33, 11]
    if wrap:
        # Put the *rejected* token in the first wrapped slot.
        prompt = [11 + (i*37) % 1009 for i in range(1024)]
    previous = d.paired_prefill
    try:
        d.paired_prefill = False
        cold = list(d.generate(prompt, steps=8, stop_ids=()))
        d.paired_prefill = True
        for opts in (dict(lookahead=True), dict(pipeline=True)):
            if list(d.generate(prompt, steps=8, stop_ids=(), **opts)) != cold:
                raise RuntimeError("paired prefill or verification differs from serial")
        d.save_prefix(prompt[:-1])
        d._check(d.lib.ink_restore_prefix(d.handle))
        for i in range(0, 8, 2):
            a = prompt[-1] if i == 0 else cold[i-1].token
            hit = i % 4 == 2
            b = cold[i].token if hit else (cold[i].token + 1) % 200058
            results = d._verify_pair(a, b, 0, i)
            if len(results) != 1+int(hit):
                raise RuntimeError("unverified speculative result")
            if not hit:
                token, data, _ = d.step(cold[i].token, step=i+1)
                results.append((token, data))
            if results != [(r.token, r.payload) for r in cold[i:i+2]]:
                raise RuntimeError("incorrect trace after a paired decision")
        if list(d.generate(prompt, steps=8, reuse=True, stop_ids=(), lookahead=True)) != cold:
            raise RuntimeError("lookahead contaminated the prefix snapshot")
        pending = d.generate(prompt, steps=8, reuse=True, stop_ids=(), lookahead=True)
        next(pending)
        pending.close()
        if list(d.generate(prompt, steps=8, reuse=True, lookahead=True,
                           stop_ids=(cold[0].token,))) != cold[:1]:
            raise RuntimeError("lookahead failed cancellation or early stop")
    finally:
        d.paired_prefill = previous
    print("Paired hit, miss, cancellation and restoration passed at", len(prompt), flush=True)


def check(d, extended=False):
    prompt = [11,22,33]
    def record(ids, n=1, **opts):
        return list(d.generate(ids, steps=n, stop_ids=(), **opts))
    first = record(prompt, 2)
    pending = d.generate([11,22,34], steps=3)
    next(pending)
    pending.close()
    again = record(prompt, 2)
    if first != again:
        raise RuntimeError("request reuse")
    changed = record(prompt, edit=lambda i: (3, np.ones(2304,np.float32)), intervention="test")
    if (changed[0].payload[:9216] != first[0].payload[:9216]
            or changed[0].payload[9216:13824] == first[0].payload[9216:13824]
            or changed[0].payload[13824:] == first[0].payload[13824:]
            or record(prompt)[0] != first[0]):
        raise RuntimeError("edit isolation")
    if first != record(prompt, 2, pipeline=True):
        raise RuntimeError("pipelined feedback")
    pending = d.generate(prompt, steps=8, pipeline=True)
    next(pending)
    pending.close()
    if (first != record(prompt, 2, pipeline=True) or len(list(d.generate(
            prompt, steps=8, pipeline=True, stop_ids=(first[0].token,)))) != 1):
        raise RuntimeError("pipeline cancel or early stop")
    opts = dict(settings=Settings(.65,.95), seed=42)
    if record(prompt,3,**opts) != record(prompt,3,**opts):
        raise RuntimeError("stochastic replay")
    d.save_prefix(prompt[:-1])
    if first != record(prompt,2,reuse=True,pipeline=True):
        raise RuntimeError("fork changed the trajectory")
    for k in (1,2,3):
        branch = record(prompt,2,reuse=True,edit=lambda i: (k, np.ones(2304,np.float32)) if i==0 else None,
                        intervention=f"endpoint-{k}")
        n = (k-1)*4608
        if (branch[0].payload[:n] != first[0].payload[:n]
                or branch[0].payload[n:n+4608] == first[0].payload[n:n+4608]
                or branch[0].payload[13824:] == first[0].payload[13824:]
                or record(prompt,2,reuse=True) != first):
            raise RuntimeError("fork contamination")
    if record(prompt,3,reuse=True,**opts) != record(prompt,3,**opts):
        raise RuntimeError("seeded fork")
    try:
        record([11,23,33],reuse=True)
    except ValueError:
        pass
    else:
        raise RuntimeError("incorrect prefix accepted")
    print("Saved prefix, three intervention forks, restore and mismatch rejection passed",flush=True)
    print("A/B/A, cancellation, intervention, pipeline stop and seeded replay passed", flush=True)
    from bench.audit_capture import audit
    from trepannink.__main__ import archive
    from trepannink.loop import _digest, _WEIGHTS_BY_CONFIG
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"rows"
        source = dict(backend="native", head_dtype=d.head_dtype, requested_steps=8,
                      checkpoint=_WEIGHTS_BY_CONFIG[_digest(Path("/model/config.json"))])
        archive(path, prompt, d.generate(prompt, steps=8, pipeline=True), provenance=source)
        print("Independent audit", audit(path,prompt,8))
    for n in ((8,64,256) if extended else (8,64)):
        durations = {False: [], True: []}
        expected = None
        for r, pipeline in enumerate((False, True, False, True, True, False, False, True)):
            t = perf_counter()
            digest = hashlib.sha256()
            count = 0
            for row in d.generate(prompt, steps=n, request=r, stop_ids=(), pipeline=pipeline):
                digest.update(row.payload)
                digest.update(row.token.to_bytes(4, "little"))
                count += 1
            dt = perf_counter()-t
            if count != n or (expected is not None and digest.digest() != expected):
                raise RuntimeError("incomplete or unstable greedy trace")
            expected = digest.digest()
            if r >= 2:
                durations[pipeline].append(dt)
        for pipeline, times in durations.items():
            print("Greedy", n, "queued" if pipeline else "serial", "seconds", np.round(times,6).tolist(),
                  "tokens/s", round(n/median(times),3), "verified trace", digest.hexdigest(), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", action="store_true")
    p.add_argument("--hf-scales", action="store_true")
    p.add_argument("--extended", action="store_true")
    p.add_argument("--window-check", action="store_true", help="exercise a rejected ID at the first window wrap")
    args = p.parse_args()
    if "torch" in sys.modules:
        raise RuntimeError("native check must run without a tensor framework")
    capacity = 1031 if args.window_check else (258 if args.extended else 128)
    with Decoder("/model", capacity, profile=args.profile, hf_scales=args.hf_scales) as decoder, np.load(Path("oracle.npz"), allow_pickle=False) as f:
        print("Loaded native decoder", flush=True)
        oracle = dict(f)
        anchored = replay(decoder, oracle, True)
        sequential = replay(decoder, oracle, False)
        compare_routes(anchored, sequential)
        if args.profile:
            data = []
            for row in decoder.generate([11,22,33], steps=24, stop_ids=()):
                data.append(decoder.timings())
            stages = np.stack([x["layers"] for x in data[2:]])
            print("Stage ms, pre/attn/mid/moe/post", np.median(stages.sum(1),axis=0)/1000)
            print("Head ms", np.median([x["head"] for x in data[2:]])/1000)
            print("Layer median us", np.median(stages,axis=(0,1)))
        else:
            paired_check(decoder, args.window_check)
            check(decoder, args.extended)


if __name__ == "__main__":
    main()
