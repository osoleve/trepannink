# Trepannink output head

Run `make test` here on a GB10 with CUDA 13. This builds `libinkhead.so`,
builds `../libinktrace.so` if needed and runs a synthetic test.
The only runtime dependency beyond the system
libraries is CUDA. No checkpoint or tensor framework is required.

## Integration

[inkhead.h](inkhead.h) exposes `ink_head(hidden, weight, logits, sampled_id, stream)`.
All buffers are caller-owned, contiguous, disjoint and on the current CUDA device.

| Argument | Storage |
| --- | --- |
| hidden | BF16 final normalized state, 2,304 values, aligned to 16 bytes |
| weight | BF16 row-major untied head, 2,304 values per row, aligned to 16 bytes |
| logits | Writable FP32 array of 200,058 values |
| sampled_id | Writable 32-bit integer scalar |
| stream | CUDA stream handle or null for the default stream |

Only the first 200,058 rows participate, including when the matrix has
201,024 padded rows. The projection has no bias. One warp computes each dot
product using FP32 accumulators. The original functions round the sum to
nearest-even BF16. The `_fp32` variants retain the FP32 sum. Both write
`30.0f * tanhf(sum * (1.0f / 30.0f))` to the FP32 output. This choice
applies to both single and paired projections with either weight layout.
See the [full-vocabulary check](../../bench/numerics.md). A second kernel
selects the smallest index attaining the maximum stored logit. NaNs outrank
numeric values, with the first NaN winning.

The function allocates no storage and enqueues both kernels asynchronously.
A zero return means launch success, -1 means a null or misaligned buffer,
and a positive return is a CUDA error. Check completion on the stream for
asynchronous errors. Pass the same logits, sampled ID, and stream to
[`ink_submit`](../inktrace.h) to record the result. On a full ring, drain and
retry submission before reusing outputs. Keep inputs and outputs live until
all queued reads complete.

## GB10 smoke test

On 2026-12-29 with CUDA 13.0.88, `sm_121`, and driver 580.196.07,
[smoke.cpp](smoke.cpp) checked every logit twice. The CPU sums integer
products and applies the common scale, rounds to BF16 in software, and uses
`std::tanh(r / 30.f) * 30.f`. Values were chosen so the FP32 dot sums are
exact in any reduction order. BF16 rounding changed 190,155 initial sums.
Maximum absolute error was 0.000003815 against a tolerance of 0.000006.
The final row won first. Copying it to row 37 produced the expected tie
winner of 37. Negating the hidden vector selected 190777.

The integrated test uses a one-slot ring and alternates two sets of three
synthetic BF16 states. The third state feeds the head. On the same stream,
`ink_submit` captures all states, logits and sampled ID. The CPU verifies
metadata and ID, compares all state and logit bytes, and releases the slot
before the next call. Logit byte references come from the untimed GPU
outputs already checked against the independent CPU calculation.

| Scope | Clock | Calls | Mean ms |
| --- | --- | ---: | ---: |
| Projection, softcap and greedy selection | CUDA events | 8 | 3.7784 |
| Head through CPU verification, release and final empty check | C++ steady clock | 8 | 3.898508 |

The second run took 31.188061 ms in total for eight 814,060-byte records,
including the sampled ID. Both timers exclude setup. The first uses one
fixed input and the second alternates inputs. The different clocks and
workloads make subtraction unsuitable for isolating trace overhead.
Peak explicit device allocations total 922,699,756 bytes, plus one pinned
host slot, CUDA runtime overhead and a separate host copy of the matrix.
Real weights can introduce reduction-order differences at BF16 rounding
boundaries. This test cannot establish checkpoint parity or decode speed.

## Lossless cache and two-input projection

The optional cache trades device memory for fewer bytes read per projection.
Allocate `ink_head_pack_bytes()` bytes at 256-byte alignment, then enqueue
`ink_head_pack(weight, packed, stream)` once before capturing the decode graph.
The current cache occupies **693,200,970 bytes** in addition to the raw
matrix. Keep both buffers alive. Repack if the weights change. Order every
reader after packing on the same stream or use an event dependency.

[The codec](packed.cuh) groups 256 consecutive BF16 weights into one tile.
If the exponents span at most 15 steps, each 12-bit value stores its sign,
seven mantissa bits and the four-bit difference from the minimum exponent.
The tile occupies 384 bytes plus one byte for that minimum. A metadata value
of 255 selects the original BF16 tile for wider spans or an all-255 exponent
tile. Decoding restores the original bits before any floating-point operation.

- `ink_head_packed(hidden, weight, packed, logits, id, stream)` projects one input.
- `ink_head_pair(h0, h1, weight, logits0, logits1, id0, id1, stream)` projects
  two independent inputs while sharing each loaded pack of weights.
- `ink_head_pair_packed(h0, h1, weight, packed, logits0, logits1, id0, id1, stream)`
  also shares unpacking. Each input has independent accumulators, softcapped
  logits and greedy selection. All buffers follow the single-input rules.

### Reproduce the synthetic comparison

Run `make test-packed` in this directory. The test checks every unpacked
weight bit and includes all 65,536 BF16 patterns. For projection it regenerates
the edge-case tiles with finite data. About one tile in 71 forces a fallback.
It checks both complete score vectors and both selected IDs against separate
raw projections, then times warmed CUDA graphs with CUDA events.

The following GB10 results are medians of six rounds with alternating order
and five graph replays per round. Each single-input graph makes two calls,
so the reported single-input time divides by two. The pair time covers both
inputs in one call.

| Weight path | One input, ms | Two inputs together, ms |
| --- | ---: | ---: |
| Raw BF16 | 3.8770 | 3.9671 |
| Lossless cache | 2.9113 | 2.9753 |

These measurements include projection, softcap and greedy selection.
They exclude packing, trace transport and the rest of the decoder.

## Check the same scores in each selector

The C entry point `ink_greedy(logits, sampled_id, stream)` exposes the exact
greedy kernel used by `ink_head`. It accepts the same caller-owned buffers.
After exposing this entry point we repeated the synthetic tests. The head
alone averaged 3.8187 ms. Eight integrated calls took 30.839528 ms in total,
or 3.854941 ms each including CPU verification and drain.

Run [the independent weight check](../../bench/head_check.py) with
`python -B -m bench.head_check` from the repo root in the isolated room.
It uses PyTorch to supply sixteen synthetic BF16 inputs normalized to unit
RMS before conversion and the pinned research checkpoint's actual output
weights. It runs the native head and the reference head on each input.
For each of the resulting **32** score buffers it compares the native
selector, PyTorch argmax and a separate NumPy argmax on a CPU copy.

On GB10, all 32 same-buffer checks passed and all 16 head pairs chose the
same token. Of 3,200,928 paired scores, 4,215 differed and 2,946 differed
by more than 0.00001. Maximum absolute difference was 0.015555. All
13,024,960 logical trace bytes were checked. Synthetic hidden states
don't test the frequency of close decisions in real trajectories.
This check doesn't call vLLM or identify the reason its output diverged.
