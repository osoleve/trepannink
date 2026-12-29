"""Run from the checkout with python -m native.sampler.benchmark."""
from statistics import median
from time import perf_counter_ns

import numpy as np

from trepannink.engine import VOCAB
from trepannink.gpu_sampling import GpuSampler
from trepannink.native import select
from trepannink.sampling import Settings


def main():
    rng = np.random.default_rng(1700)
    rows = rng.normal(size=(64, VOCAB)).astype(np.float32)
    draws = rng.random(len(rows))
    settings = Settings(.65, .95)
    with GpuSampler() as gpu:
        answers = []
        for sample in (select, gpu):
            for row in rows[:5]:
                sample(row, .5, settings)
            times, results = [], []
            for row, u in zip(rows, draws):
                start = perf_counter_ns()
                result = sample(row, u, settings)
                times.append((perf_counter_ns() - start) / 1e6)
                results.append(result)
            answers.append(results)
            print(f"{sample.__class__.__name__ if sample is gpu else 'NumPy'} "
                  f"median {median(times):.3f} ms, p95 {np.percentile(times, 95):.3f} ms")
        if answers[0] != answers[1]:
            raise RuntimeError("different decisions on synthetic draws")
        print(f"{len(rows)} matching token and support pairs")


if __name__ == "__main__":
    main()
