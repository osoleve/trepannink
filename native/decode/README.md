# Inkling 2 Mini on GB10

This is a single-owner library. Use [the Python loader](../../trepannink/native.py)
to verify the checkpoint and packed schema before calling into C++. The C ABI
assumes verified pointers, sizes, tensor names and strides. The native process
links CUDA and cuBLAS. It needs no PyTorch, Transformers or Triton.

The loader copies verified weights into the CUDA arena. Direct file-backed
weight reads were retired after inconsistent cold replays. The shared
trace ring is independent of weight loading. Optionally set
`release_file_cache=True` to advise Linux to drop clean shard pages.

`Decoder(..., head_dtype="float32")` keeps the projection in FP32 through
softcapping. The default `"bfloat16"` rounds once before softcapping for
older research captures. See [the comparison](../../bench/numerics.md).

## One position

1. Normalize the token embedding. Process layers 0–5 once, 6–17 three
   times and 18–23 once. Give each of the 48 visits its own recurrent state.
   On a repeat, restart at the entrance to layer 6. Save the previous pass's
   outputs at 11 and 17 for cross-pass retrieval. An endpoint edit changes
   that pass's layer 17 output before the next stage sees it.
2. Use the attention residual queries and controllers to assemble Q, K and V
   inputs. Run gated attention with eight KV heads, 24 query heads, four
   convolution taps and relative position terms. Every sixth layer has full
   history. Other layers retain a circular 1,024-token window.
3. Convolve the attention result, retrieve the MLP input and route it to
   eight of 128 [packed experts](moe_test.md). Convolve their weighted sum
   and add the residual. The early 20 layers use NVFP4. The last four use
   MXFP8. We unpack only selected weights in the dot products.
4. After the last visit, retrieve the final residual, normalize and apply
   the [output head](../head/README.md). The prefix-only graph skips the head.
   The prediction graph computes all scores and the lowest-ID greedy maximum.
   Publish endpoints, scores and ID to the [ring](../README.md).

The publisher reads the retained outputs of visits 17, 29 and 41 directly
from rows 126, 210 and 294. An intervention runs before publication, and
the same stream orders publication before the next forward reuses the rows.

For block prefill the router gives each selected expert a contiguous
range of groups. Each group contains one to five token slots. For up to
four rows of input with row-major weights, the [four-client kernel](../../bench/four-experts.md)
walks a flat list of three-row strips. Consecutive blocks work on adjacent
output rows of the same expert. This includes the active subsets of the
four-lane decoder. The other grouped kernels move across groups in x and
strips of four matrix rows in y. Every valid slot has one writer. Mixing still
uses sorted expert IDs. The [replay diagnostic](../../bench/expert-traffic.md)
compares the grouped result with serial evaluation on all 48 visits.

Default block prefill accepts exact lengths up to 32. Each prompt projection
shares a decoded weight row across warps in one CUDA block. A warp computes
two positions through length 16 and four above it. Only live rows are
written. The largest projection uses a spare MiB in the prompt workspace.

Attention consumes those projections in tiles of at most 16 positions.
Each position reads earlier raw projections for convolution and only the
causal prefix of the tile's new keys and values. Delaying writes to the
ring until those reads complete keeps old keys alive across a wrap.
The commit also reconstructs the pre-final history for a fork. Large
context limits reduce the number of simultaneous full-attention positions
to fit the same 8 MiB scratch space. See [measurements and tests](../../bench/attention-tiles.md).

A new shape runs eagerly while the host records the same operations
for reuse. No padding enters the state. The
single-stream graph for each length is shared by ordinary prefill and
first predictions. Wide prompts have distinct graphs for fresh, continuing
and aligned snapshot calls. Multi-lane serving feeds the last token to
decode. Two lanes cache small prompt graphs. Four lanes run prefill eagerly
to bound graph storage and cache a decode graph per active slot mask.
CUDA graphs stay allocated until decoder close.

In [four-lane mode](../../bench/four.md), the active slots share dense
and expert projections. Attention and residual convolutions address each
slot's own cache at its own position. For multiple independent sequences
the attention kernels share a launch when the score and partial-sum
buffers fit. Each warp scores three query heads against a shared key.
Larger contexts fall back to the per-slot schedule on the affected layers.

For [four active rows](../../bench/four-shared.md), the controllers
reuse each rank's down weights and each output channel's up weights.
Every row keeps the scalar reduction order. On ungated sliding layers,
the lane decoder sends a single normalized input to the query, key
and value projections. Cross-pass controllers still produce three
separate inputs. Controller normalization still runs in its own kernel.

Two optional checkpoints per slot hold a prompt and a conversation fork.
Each copies convolution histories and sliding windows. The full-attention
prefix stays in place because appending tokens cannot overwrite it. A
restore invalidates any longer checkpoint before new tokens can overwrite
its full-attention rows. A slot reset invalidates both checkpoints.

### Four-lane feedback

The Python four-lane reader borrows one trace at a time and copies it
directly into immutable bytes before releasing the slot. Sequence,
request, step, size and vocabulary are checked in the decoder. Python
still checks all three vectors and the scores for finite values and
verifies the greedy ID before making any record in the batch available.

When all active jobs share one [CUDA sampler](../sampler/README.md),
the scheduler draws a uniform from each request's RNG in physical slot
order and samples on the decoder stream. A sampled stop token blocks
the next launch unless its request ignores EOS. The host checks the
original token ID, including for a restricted output vocabulary.
With four continuing jobs and space for two replies per job, it can
queue one more forward while the host reads the current traces. The
device maps each sampled row to its original token ID before the
embedding lookup. The next forward's outputs stay on device until the
scheduler confirms the same mask, request IDs, steps and tokens.
Four ring slots suffice.

The extra forward leaves the logical positions unchanged. A disconnect
or change of batch restores all four convolution histories per visit
and any overwritten sliding keys, values and compact tags.
Uncommitted full-attention rows are outside the live prefix. The undo
buffer uses about 8 MiB and leaves both checkpoint banks intact.
See [the replay and cancellation checks](../../bench/four-feedback.md).

### Optional tensor prefill

The Python equivalent of `--tensor-prefill` is
`Decoder(..., block_prefill=True, prefill_window=2048, mma_attention=True)`.
The independent switches allow timing the expert and attention schedules
separately. Window choices are powers of two from 32 to 2,048.
Rebuild with cuBLAS from the CUDA
toolkit. Override `CUDA_LIBDIR` if the libraries live outside the usual
toolkit layout. The decoder serializes cuBLAS calls on its own stream.

Wide blocks have a multiple of 32 real rows. The first such block reserves
656 MiB plus a 16 KiB header for prompt, residual and expert storage.
The cuBLAS handle has an additional 8 MiB workspace. Cancellation is checked
between windows. Shorter remainders run separately. The router still picks
eight experts per position and every slot has exactly one writer. Projection
and value calculations may use a different accumulation order. See the
[numerical comparison](../../bench/tensor-tuning.md) before using these
states as a reference. For incremental requests the final token runs alone
when its tail would use tensor arithmetic. This keeps last-token edits on
the same schedule as a fresh incremental request.

With both tensor switches active, fresh blocks of at least 256 tokens
stage contiguous KV for a whole visit. Groups of up to 256 queries share
rectangular score and value products. Future keys are masked before the
softmax. The window also masks keys more than 1,023 positions back on
sliding layers. By default continuations read the existing ring in causal tiles.

Add `nvfp4_prefill=True` or `--nvfp4-prefill` for SM121 block-scaled
expert prefill. The CLI requires `--tensor-prefill`. The Python API needs
a prefill window. By default this repacks **only the device copy** of the first
20 layers' expert weights in place, in tiles of 16 outputs by 64 inputs.
The short kernels read this layout with their usual BF16 arithmetic.
Set `row_major_experts=True` to keep the checkpoint layout and gather
weights inside the wide kernels. Four-lane NVFP4 chat uses this option.
On wide blocks the router uses tensor cores and each NVFP4 expert product
gets quantized activations. MXFP8 layers retain BF16 activations.
See the [checks and numerical differences](../../bench/compute.md).

`partial_tiles=True` opts into unaligned wide prefill on GB10. It needs
`block_prefill=True`, `mma_attention=True`, `nvfp4_prefill=True` and a
`prefill_window` greater than 32. A final partial tile can use different
arithmetic. For continuations the full-attention scratch buffers use
the live length while KV storage retains its original capacity.
The request length checks for queued predictions and aligned snapshots
are unchanged. The chat server and the four-client
[replay and simulator](../../bench/four-partial.md) expose this option as
`--partial-tiles`. Keep the setting fixed across forks.

With partial tiles enabled and a window of at least 256 rows, set
`linear_continuations=True` (chat and replay flag `--linear-continuations`)
to extend the contiguous path to a block of at least 256 new rows after
a nonempty prefix. Smaller blocks retain the tiled implementation.
The host supplies the exact exclusive end of the block. A continuation
with this position-dependent shape never replays a graph captured at a
different starting position.

Sliding layers copy up to 1,023 old rows from the ring in chronological
order before publishing new rows. Full layers append in place and read
the entire live cache. Both paths mask future keys. The query stripe
shrinks as a full history grows to keep the rectangular score matrix
inside the existing 96 MiB attention workspace. The maximum context is
unchanged. See [numerical checks and timing](../../bench/four-linear.md).

### Prediction and rewind

`ink_queue_prompt` takes 2 to 32 real IDs or a wide block and queues prediction zero.
It saves the last row when each loop finishes, normalizes the final state
using that row's residual blocks, and runs one output projection. Feedback
then continues at the next position. The caller reads the normal trace
and either requests greedy feedback or drains before sending a sampled ID.
A one-position tail uses the standard single step. Explicit edits, vision
embeddings and lookahead keep their separate prediction step.

`ink_queue_aligned` predicts from a fresh wide block and saves its
prefix through position `count - 65` inclusive. The Python caller checks
`can_save_aligned(len(ids))` before using `generate(..., save_aligned=True)`.
The count must be a multiple of 64 from 128 to the window size. Only one
forward pass runs. The snapshot receives its own KV slots and histories
before the live suffix can overwrite them. A hit uses `reuse=True` with
matching prefix IDs. Keep the prompt split fixed when comparing traces.

An incremental snapshot stops one position before the live state. We
preserve the three prior inputs to each convolution before the last row
updates them. Save and restore transfer those histories and the live KV
slots, while a reset clears histories only. At a sliding-window wrap the
last row may have overwritten the oldest slot. On restore the next input
writes that same slot before attention reads it. The transport publishes
decision zero before copying the snapshot on the same stream, so queued
feedback cannot mutate the state until the copy is complete.

The three-slot queue overlaps GPU feedback and CPU consumption. One stream
orders the result, publication and next input. The reader waits for the oldest
event before copying and releasing its slot. A reset clears the histories
without rewinding the transport sequence. Saving a prefix copies the live
slots and histories on device. Restoring copies them back and restores the position.
Budget for a second cache if you plan to fork.

## Sharing weight reads

The two-position graphs share weight reads in attention, the output
projection and any experts selected by both positions. Each token keeps
its own accumulators and reduction order. Attention updates K/V and
convolution histories in chronological order. Each of the 48 visits keeps
separate histories. Known prompts use pairs and an optional singleton.

Greedy lookahead uses a request-local table. Find the longest previously
seen suffix of two to five token IDs and try its most recent continuation.
If no suffix matches or only one prediction remains, run a single step.
The two-position graph calculates the first winner independently. If the
guess matches, return both verified predictions. A miss publishes only
the first record and restores all four convolution histories immediately
after position one. The next forward overwrites the rejected position's
KV slot before reading it. This works at a sliding-window wrap because
the accepted first position is never recomputed. The Python iterator
checks stop IDs between accepted records and tracks the exact prefix and
uniform draw separately for each one.

Packing is independent of pairing. At load time the [shared codec](../head/packed.cuh)
stores a common exponent base per tile of 256 BF16 values. When the exponent
span fits in four bits, each value needs just 12 bits including sign and
all mantissa bits. Exceptional tiles use the original BF16 matrix. The
decoder keeps both allocations, trading capacity for bandwidth. CUDA
reconstructs the original BF16 words before arithmetic. The original
checkpoint never changes. The attention cache occupies 971,536,384 bytes
across 24 physical layers and the head cache uses 693,200,970 bytes.
Set `packing` to `"head"`, `"attention"`, `"both"` or `"none"`.

## Diagnostics

`step(debug=True)` returns the embedding at row 0 and the final normalized
state at row 337. For visit `v`, rows `1 + 7*v` through `7 + 7*v` hold the
Q/K/V inputs before their projections, attention output, MLP input, MLP
output and post-block state. The layer 17 endpoints are rows 126, 210 and
294. Interpret the raw words as BF16. Use the optional `routes` output for
the actual router choices. Each invocation fills 48 consecutive 576-byte
rows in visit order. The expert IDs are in accumulation order, so read
their weights in that same order. The remaining 128 scores are in expert
ID order. The route checker also recomputes top eight and the 8/9 gap on CPU.

`Decoder(..., profile=True)` adds GPU timestamp kernels. Call `d.timings()`
after a serial prediction for time in microseconds. The five columns per
visit cover pre-attention, attention, MLP preparation, expert execution,
and post-MLP work. Disable profiling for speed tests. `graph=False` runs
ordinary launches. `hf_scales=True` rounds NVFP4 maxima and divisors once
on the GPU for a loader sensitivity experiment. The source shard stays
read-only. The default preserves the checkpoint's FP32 scale parameters.

## Standalone kernel checks

Run these from `native/decode` on a GB10. The fixtures use synthetic weights.

```sh
make -j4
OPENBLAS_NUM_THREADS=1 python3 attention_test.py
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_121 residual.cu residual_test.cu -o /tmp/ink-residual
/tmp/ink-residual
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_121 moe.cu moe_test.cpp -o /tmp/ink-moe
/tmp/ink-moe
```

[End-to-end checks and limits](../../bench/native-results.md)
