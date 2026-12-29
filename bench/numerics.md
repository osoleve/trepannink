# Why 198 and 220 tied

**2026-12-29 · Inkling 2 Mini release · GB10 · three passes**

Given just token 11, the original native decoder chose 198 and the
running vLLM service chose 220. We can flip the native winner by changing
one rounding step after the entire model has run.

## The last operation that matters

The input to the output head is a vector of 2,304 BF16 values. We took
the exact same vector and unembedding weights and computed each dot
product independently in FP64. The head applies a softcap of
`30 × tanh(dot / 30)`.

| Computation on that state | Token 198 | Token 220 | Winner |
| --- | ---: | ---: | ---: |
| FP64 dot product | 34.49986451 | 34.54209835 | 220 |
| Dot rounded to BF16 | 34.5 | 34.5 | 198 by tie rule |
| Softcap of the unrounded FP64 dot | 24.53257745 | 24.54655261 | 220 |

Both native modes accumulate in FP32. Rounding that sum to BF16 before
the softcap collapses the two candidates to one score. The greedy selector
correctly picks the smaller ID. Keeping FP32 gives 220 a lead of 0.013979,
within 0.000004 of the FP64 gap. There is no change to the selector.

The release **chat server** now defaults to `--head-dtype float32`. The
**offline native CLI and Decoder** retain `bfloat16` for reproducibility.
Use the same explicit value when comparing runs. Both modes store FP32
scores. New native capture receipts, individual records, server startup
and observation frames identify the precision. Older receipts have
unknown precision. Rebuild the native library when upgrading.

## Reproduce the head check

From the repository root on GB10 with the pinned release weights, NumPy
and a CUDA build environment, run

```sh
make -C native/decode -j4
make -C native/head test-packed
export OPENBLAS_NUM_THREADS=4
python -m bench.precision "$MODEL" --extra 54
TREPANNINK_NUMERIC_MODEL="$MODEL" python -m unittest discover -s tests -p test_mlp_overrides.py
TREPANNINK_LANES_MODEL="$MODEL" python -m unittest discover -s tests -p test_lanes.py
```

[The benchmark](precision.py) forces the same IDs in both arms. It starts
with `11 22 33 11 220 15 13 20 33 11` and appends 54 seeded synthetic IDs.
Each step consumes the next prescribed ID even if its prediction differs.
The two arms load sequentially. The FP64 check reads the unembedding
matrix in chunks, independent of CUDA weight packing.

* All 338 debug rows matched bit for bit at all 64 positions. One
  winner changed, at the first position. There was one BF16 top tie and
  no FP32 top ties.
* We checked all 12,803,712 scores per mode. The largest absolute FP32
  difference from the FP64 calculation was 0.00000665. The largest total
  variation distance between the corresponding softmaxes was 0.000000586.
* BF16 rounding is discontinuous. At 136 scores the FP32 reduction and
  FP64 projection landed far enough apart after rounding to exceed the
  0.00001 softcap tolerance. Every one was compatible with a discrete
  BF16 value in the computed reduction error interval. The maximum
  score difference was 0.09505 and maximum total variation was 0.00000491
  against the BF16-rounded reference.
* The largest total variation between the two native settings was 0.01035.
  This measures the change in a distribution at a fixed prefix. It tells
  us little about free-running sequences after the first different token.

The synthetic CUDA test exercises a tie with single and paired inputs,
raw and packed weights. Both precision settings also matched serial
trace bytes with two independent lanes. The FP32 server passed all five
[chat checks](serving.md) and an isolated Hermes client test including
a scripted tool result, streamed reply, two color images, repeat sampling
and recovery after an early close. All 2,242 frames across 13 test
requests identified FP32. No production gateway was switched.

## What matching the winner leaves open

A second GB10 served release with vLLM build
`0.35.0rc1.dev848+gfde35c463`. The Inkling config in that installation
defaults to a float32 head and the release settings had no override.
We requested one greedy prediction with five log probabilities for
each of the ten successive token-ID prefixes. The FP32 native winners
matched all ten. The previous BF16 setting matched nine.

| Prefix length | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM winner | 220 | 11 | 11 | 220 | 15 | 13 | 20 | 33 | 11 | 220 |
| Shared top-five IDs, BF16 | 4 | 5 | 5 | 4 | 4 | 4 | 5 | 5 | 5 | 5 |
| Shared top-five IDs, FP32 | 4 | 5 | 5 | 4 | 4 | 4 | 5 | 5 | 5 | 5 |

We sort native scores descending, break ties by lower ID and count set
intersection with the five IDs returned by the service. The repeat gives
**46/50** in both modes. This supersedes the earlier 47/50. The difference
in that count remains unexplained. Alternate choices at the BF16 cutoff
can lower the repeat count but cannot raise it to 47.

The live log-probability difference for 220 minus 198 was +0.039347.
The native FP32 gap was +0.013979. Here are two additional controls.
They require separate frameworks and are outside `bench.precision`.

### Independent forward pass

We used Transformers 5.24.1 with the [pinned implementation](../trepannink/loop.py)
and PyTorch 2.14.0+cu130. To fit the memory budget, we materialized the
selected expert matrices on demand using the Transformers dequantizer
and interleave operation. Attention and expert evaluation ran in eager
mode with a fresh cache per condition. Each resulting hidden state went
through both the normal BF16 head and a BF16 matrix multiply with FP32
output, followed by the model's softcap.

| Expert scale loading | FP32 dot 198 | FP32 dot 220 | BF16 winner | FP32 winner |
| --- | ---: | ---: | ---: | ---: |
| Original scale precision | 34.506153 | 34.522636 | 198 (tie) | 220 |
| Conversion through BF16 | 34.540501 | 34.555805 | 198 (tie) | 220 |

With original scales and FP32 heads, native versus eager softmax total
variation was 0.00345 at the disputed position and 0.01348 at the median
of ten. One BF16 coordinate already differed on the first visit's query
input. The FP64 test above validates the readout on a particular native
state. End-to-end equivalence is a separate question.

### Replacing one expert block at a time

We reset to input 11, supplied the current MLP input to an offline vLLM
`Inkling2MoE` module (single rank, SM120 path) and replaced that visit's
combined expert output in the native decoder. We kept earlier replacements
and regenerated all later states. Each of the 48 runs added one visit.
We checked that everything before that visit's output was bit-identical
to the previous run. Giving all 48 native outputs back to the decoder
reproduced the original routes, states and scores. Resetting after the
last substitution also restored the original states.

* When given the same input, both routers picked the same set of eight
  experts at every visit. Median relative L2 difference in the combined
  expert output was 6.41%. The offline path quantizes activations as well
  as weights. Native keeps BF16 activations and mixes after projection.
* As the substituted outputs propagated, 15 of the 48 expert sets in the
  final run differed from the unmodified trajectory. The leading token
  switched six times as we extended the substituted prefix. The final
  gap was +0.228485. Total variation against eager rose from 0.00345 to
  0.04119 on this one input.
* The offline build shared the SM120 expert kernel source with the live
  installation. Other code differed, including activation and buffer
  handling. This experiment measures sensitivity to the expert path.
  It cannot attribute the exact live margin to any one kernel.

For a local substitution, use zero-based visit indices. The router still
runs. Debug row `7*i+5` contains its input and `7*i+6` contains the combined
expert output used by the convolution. Supply a finite vector of 2,304
BF16 values as uint16 bit patterns. This bypasses graph replay for one
serial step. Reset or restore the same prefix before comparing branches.

```python
import numpy as np
from trepannink.native import Decoder, ROUTE

with Decoder(model_path, 16, head_dtype="float32") as d:
    d.reset()
    _, payload, states = d.step(11, debug=True)
    i = 15
    d.reset()
    routes = np.empty(48, dtype=ROUTE)
    _, replay, patched = d.step(11, routes=routes, debug=True,
                                mlp_overrides={i: states[7*i+6]})
    assert replay == payload and np.array_equal(states, patched)
```

## A separate cold-start failure

The old direct file-mapping experiment sometimes gave different results
when replaying identical IDs. With packing disabled and no output head
running, we captured a failing first pass and a matching pair of warm
replays. The first five tokens agreed. At input six (ID 15), rows 0–110
still matched. The first difference was the expert output at zero-based
visit 15, row 111. Of 2,304 channels, 1,467 differed, with relative L2
error 0.00470 against replay. Across the first ten inputs, the warm
trace and a copied-weight run on another GB10 had equal hashes for all
337 computed rows per input. The final readout row was excluded.

This localizes one failure. Its underlying trigger is unknown. The loader
now rejects direct file-backed weights and uses copied weights. The
CPU/GPU trace ring remains shared. These checks cover the release model
and a small synthetic sample. They cannot establish a failure rate,
behavior on another checkpoint or long-run service reliability.
