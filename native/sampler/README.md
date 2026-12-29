# CUDA sampler

Run from the repository root on a GB10 with CUDA 13 and NumPy.

```sh
make -C native/sampler
TREPANNINK_TEST_CUDA=1 python3 -m unittest discover -s tests -p test_gpu_sampling.py
python3 -m native.sampler.benchmark
```

```python
from trepannink.gpu_sampling import GpuSampler
from trepannink.sampling import Settings

with GpuSampler() as sample:
    token, retained = sample(scores, 0.375, Settings(temperature=.65, top_p=.95))
```

Reuse one sampler across steps on the same CUDA device. The caller supplies
the exact uniform in [0, 1) and a finite NumPy float32 vector of up to
200,058 scores. The original scores remain available for inspection.
Temperature zero uses NumPy argmax on the already available host vector.

For positive temperature, CUB sorts descending with stable token order.
The sampler computes max-shifted exponentials and two levels of prefix sums
in FP64. It includes the first token whose CDF reaches top_p, retains all
tokens for top_p = 1, then finds the first renormalized CDF strictly above
the uniform. The sampler has no RNG state. Replay with the same backend,
build, device, scores, settings and uniform. Parallel sums and CUDA exp
can differ from serial NumPy arithmetic near decision boundaries, including
where tiny tail probabilities round away.

The benchmark warms up each sampler and compares 64 synthetic normal FP32
vectors at the full vocabulary size, with shared draws and default settings.
It measures the synchronous Python call, including validation and transfers.
It excludes initialization and model execution. On one GB10 run with CUDA
13.0.88 and NumPy 2.2.6, all 64 token and support pairs agreed. Median and
p95 times were 0.178 and 0.185 ms on CUDA, 13.122 and 13.188 ms on NumPy.
