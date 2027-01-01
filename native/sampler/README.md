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

### Four-lane decode

Rebuild both `native/decode` and `native/sampler` for on-device sampling
through `Continuous`. A shared `GpuSampler` reads the decoder's logits
on its stream. Each row has its own temperature, top-p and uniform.
The optional short list batches rows along the second grid dimension
and reads back the decisions together. Misses share the sort workspace
in stream order and need one final readback for the batch. Greedy
rows use the head's winner. Returned score indices and retained counts
use the same convention as a direct call.

Older libraries and distinct per-job samplers can still use the host
path. The public sampler always checks the supplied array and uniform.
The scheduler skips the second finite check for traces already verified
by the decoder. Custom samplers still receive the immutable scores.

## Optional short list

Use `GpuSampler(small_nucleus=True)` to try the short list before paying
for a full sort. The native capture CLI takes `--gpu-sampling --small-nucleus`
and the release server takes `--small-nucleus`. Rebuild the library first.
The default remains the CUB sort. Greedy selection is unchanged.

The CUDA preflight sums **all** max-shifted exponentials in FP64. It
collects IDs within seven temperature units of the maximum and ranks
them using the same descending score, ascending ID rule. An omitted
score is too small to precede a collected one. If the collected mass
can reach top-p, we can find the cutoff within this list and use the
original uniform to draw from the retained tokens.

The preflight falls back to sorting the original scores if more than
64 qualify, the list is insufficient, or either CDF comparison is
within `1e-8` of a boundary. The margin allows for a different FP64
addition order. This is an engineering guard, without a universal
bitwise equivalence guarantee. A top-p of one and temperatures below
`1e-6` bypass the preflight for positive-temperature draws. The
`hits` counter on the sampler counts decisions made without sorting.
Broad distributions can incur both costs. See the [measurements and
replay checks](../../bench/four-nucleus.md) before enabling it.

The benchmark warms up each sampler and compares 64 synthetic normal FP32
vectors at the full vocabulary size, with shared draws and default settings.
It measures the synchronous Python call, including validation and transfers.
It excludes initialization and model execution. On one GB10 run with CUDA
13.0.88 and NumPy 2.2.6, all 64 token and support pairs agreed. Median and
p95 times were 0.178 and 0.185 ms on CUDA, 13.122 and 13.188 ms on NumPy.
