# Inkling-2-Mini draft agreement

`trepannink.mtp.Proposer` is a CPU reference for one greedy DSpark draft
block. It verifies the release config, tokenizer, main shard and separate
MTP weights before reading them. It recomputes context attention on each call.
Use short prompts. The first call also folds the recurrent head into the
shared output projection in FP64.

Run from the repository root. The first command uses synthetic features
with real weights. The second needs the native CUDA decoder and uses
features from the target itself.

```sh
OPENBLAS_NUM_THREADS=4 TREPANNINK_MTP_MODEL="$MODEL" python -m unittest discover -s tests -p test_mtp.py
OPENBLAS_NUM_THREADS=4 python -m bench.mtp "$MODEL" --ids 123 456 789 --blocks 3
```

The diagnostic reports how many of seven proposals match consecutive
target argmax decisions before the first disagreement. Only target predictions
advance the decoder. After seven matches it takes one extra target decision
to obtain the next anchor. It runs fixed lengths even over EOS. This measures
agreement, with no speculative speedup implied.

## Inputs

Use `debug_taps(states)` on each serial `Decoder.step(token, debug=True)`
result in context order. Stack the resulting BF16 bits to shape
`[committed tokens, 4, 2304]`. The anchor is the next target prediction
and is excluded from that array. Pass endpoints alone cannot supply these rows.

| Visit | Native debug row | Feature (zero-based layers) |
| --- | --- | --- |
| 5 | 35 | Partial residual entering layer 5 |
| 23 | 161 | Partial residual entering layer 11 on pass 2 |
| 41 | 287 | Partial residual entering layer 17 on pass 3 |
| 48 | 337 | Final normalized target output |

The computation follows the installed vLLM revision `fde35c463` under
`vllm/models/inkling2/`. See `nvidia/loop.py` for the capture order,
`nvidia/dspark.py` and `nvidia/ops/dspark.py` for the transformer and
recurrent head, and `speculator.py` for anchor selection and sampling.
A normalized anchor and seven learned masks attend bidirectionally to
their block and to mixed target context. The first and last draft layers
use at most 1024 context tokens. The middle layer uses the entire prefix.
The recurrent state starts at zero with the anchor as previous token.
Each returned score vector conditions on the draft's previous greedy IDs.

NumPy approximates BF16 kernels by rounding FP32 intermediates. BLAS
accumulation, RoPE, attention and activation functions may differ from
the GPU implementation. Repeatability and agreement with a target do
not establish numerical equivalence to vLLM's draft kernels.

## CUDA draft

Build with CUDA 13 and cuBLAS. The Makefile defaults to GB10 (`sm_121`).
The standalone release test uses synthetic features. The agreement benchmark
also requires a built native target.

```sh
make -C native/mtp
OPENBLAS_NUM_THREADS=4 TREPANNINK_MTP_MODEL="$MODEL" TREPANNINK_TEST_CUDA=1 python -m unittest discover -s tests -p test_mtp_cuda.py
OPENBLAS_NUM_THREADS=4 python -m bench.mtp "$MODEL" --cuda --compare --ids 123 456 789 --blocks 3
```

```python
from trepannink.mtp import Proposer
from trepannink.mtp_cuda import GpuProposer

cpu = Proposer(model_directory)
with GpuProposer(cpu) as gpu:
    ids, scores = gpu.propose(taps, anchor)
```

The CUDA draft accepts up to 8192 committed rows. It shares the CPU model's
verified tensors and one-time FP64 fold. The normalized anchor embedding
is prepared on the host. The draft keeps the transformer, output projection
and recurrent weights resident on the GPU. It recomputes context K/V,
runs the seven recurrent choices on device and copies all seven score rows
back for inspection. Allow roughly 2 GiB for device buffers, plus CUDA
and cuBLAS overhead. Use a single device and close the proposer after use.

`--compare` compares CPU and GPU drafts for the same target prefix.
It includes the first row with different greedy IDs in the error metrics
and excludes later rows because the recurrent inputs then differ.
`accepted_prefix` counts only consecutive CUDA proposals matching the
target. The serial target still evaluates every position.

In a GB10 smoke test using the release weights, anchor 42 and synthetic
normal taps (NumPy seed 135 reset for each length), warm calls including
score transfers took about 14–16 ms on CUDA versus 406–573 ms on CPU
with four OpenBLAS threads. This excludes checkpoint verification and
folding. The first GPU call took 454 ms. Each of eight repeated GPU calls
returned identical scores for a given input. CPU and GPU matched all seven
greedy IDs for 5, 64 and 257 positions. They matched five before diverging
at 1025 positions. These timings and comparisons concern the draft alone.
