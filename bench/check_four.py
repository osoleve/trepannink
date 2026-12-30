"""Compare each compacted lane to the same decoder in single-sequence mode."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

from trepannink.lanes import Lanes
from trepannink.native import Decoder


def verify(d):
    plans = list(range(1, 16)) + [15, 15, 10, 9, 5, 15]
    starts = [1, 34, 256, 1023]
    prompts = [[(997*i + 337*t + 11) % 31001 for t in range(n)]
               for i, n in enumerate(starts)]
    ref = []
    for i, ids in enumerate(prompts):
        d.reset()
        d._prefill(ids)
        ref.append([])
        for j in range(sum(bool(mask & (1 << i)) for mask in plans)):
            token = 103*i + 17*j
            chosen, payload, _ = d.step(token)
            ref[i].append((token, chosen, sha256(payload).digest()))
    d.reset()
    lanes = Lanes(d, 4)
    for i, ids in enumerate(prompts):
        lanes.prefill(i, ids, 10+i)
        lanes.checkpoint(i)
    seen = [0]*4
    for mask in plans:
        inputs = {i: (ref[i][j][0], 10+i, j, True) for i, j in enumerate(seen) if mask & (1 << i)}
        result = lanes.step(inputs)
        for i, (chosen, payload) in result.items():
            j = seen[i]
            if (chosen, sha256(payload).digest()) != ref[i][j][1:]:
                raise ValueError(f"serial mismatch at mask {mask}, lane {i}, step {j}")
            seen[i] += 1
    for i in range(4):
        lanes.restore(i, 20+i)
    restored = lanes.step({i: (ref[i][0][0], 20+i, 0, True) for i in range(4)})
    for i, (chosen, payload) in restored.items():
        if (chosen, sha256(payload).digest()) != ref[i][0][1:]:
            raise ValueError(f"restored mismatch at lane {i}")
    print(sum(seen)+4, "serial matches including restored prefixes", flush=True)
    for i in range(4):
        lanes.reset(i)
    return lanes


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--exact", action="store_true")
    p.add_argument("--capacity", type=int, default=8448)
    args = p.parse_args()
    with Decoder(args.model, args.capacity, block_prefill=True, release_file_cache=True,
                 head_dtype="float32", prefill_window=None if args.exact else 2048,
                 mma_attention=not args.exact, nvfp4_prefill=not args.exact, row_major_experts=not args.exact) as decoder:
        lanes = verify(decoder)
        for i in range(4):
            lanes.prefill(i, list(range(i*100, i*100+1024)), 10+i)
        for n in (4, 3, 2, 1):
            times = []
            for k in range(21):
                start = perf_counter()
                lanes.step({i: (9*i+7*k, 10+i, (4-n)*21+k, True) for i in range(n)})
                times.append(perf_counter()-start)
            print(n, "lanes, median ms", round(1000*median(times[1:]), 3), flush=True)
