# Four clients, attention and the cost of writing the trace

See [the follow-up](four-compact.md) for lossless key compression and
expert scale packing on these same workloads.

**48.06 ms per four-token decode step** on the fixed Last Note replay,
down from 50.95 ms. We recovered 2.89 ms of the 7.20 ms we wanted. That
leaves **4.31 ms** to the original 43.75 ms target.

All 156 requests finished sooner than in [the expert run](four-experts.md)
and produced the same token IDs and trace hashes. Trepannink gained
5.35% in throughput and reached **94.77% of the previous vLLM rate**.

## Replaying 12 Last Note rollouts

| Four clients | Wall time | Generated tokens/s | Mean step with four decoding |
|---|---:|---:|---:|
| [vLLM](results/four-vllm.jsonl) | 436.46 s | 71.76 | Unmeasured |
| [Previous Trepannink](results/four-projection.jsonl) | 485.18 s | 64.56 | 50.95 ms |
| [Updated Trepannink](results/four-attention.jsonl) | 460.54 s | 68.01 | 48.06 ms |

We reran Trepannink once on the same DGX Spark and used the previous
same-host runs for both baselines. This comparison uses the new attention
kernel **and** direct binary trace writes. The timing breakdown below
separates their effects on four saved streams. The vLLM service was
resident throughout and its baseline used ordinary uninstrumented
completions. Trepannink recorded every token.

The [fixed workload](four.md#replaying-the-same-156-model-calls)
covers six tasks with two wordings each. Each request used its recorded
prompt, seed and response length. Inkling 2 Mini release ran at depth
three with an FP32 head, row-major expert storage, NVFP4 prefill and
both prefix checkpoints.

The [worker clock](results/four-attention-timing.json) shows where we
saved 24.64 seconds. Each step includes copying and checking the payload.
The end-to-end clock also includes the sampler, HTTP, file writes and
the time needed for all four agents to finish.

| Interval | Previous | Updated |
|---|---:|---:|
| All four decoding, 6,894 steps | 351.27 s | 331.35 s |
| Fewer than four decoding | 65.03 s | 61.66 s |
| Prompt processing | 59.95 s | 59.05 s |
| Other | 8.93 s | 8.48 s |

Both versions reused 315,896 of 366,223 prompt tokens at identical
boundaries. Median request time fell from 7.20 to 6.78 seconds. The
median per-request reduction was 4.74%. Split by output length at 64,
128, 256 and 512 tokens, the five groups each had a median reduction
between 4.4% and 5.5%. Requests overlap and share a GPU, so 156 wins
in one run are correlated.

The remaining gap to vLLM is **24.08 seconds**. Holding every other
interval fixed, matching vLLM would take 44.57 ms per four-way step.
The original 43.75 ms target came from an earlier mix of costs.

## Four agents in the simulator

The agents chose their own tool calls and the simulator determined the
next prompts. All 16 branches returned replies without errors. The
[cohort digest](results/four-attention-live-comparison.json) matched
the previous Trepannink run across the prompts, seeds, sampled IDs,
cache boundaries and trace hashes for all 69 requests.

| Four agents | Seconds | Generated tokens | Tools | Generated tokens/s |
|---|---:|---:|---:|---:|
| [vLLM](results/four-live-vllm.jsonl) | 131.14 | 9,517 | 55 | 72.57 |
| [Previous Trepannink](results/four-projection-live.jsonl) | 195.19 | 11,162 | 65 | 57.18 |
| [Updated Trepannink](results/four-attention-live.jsonl) | 179.98 | 11,162 | 65 | 62.02 |

The updated build finished **15.21 seconds sooner** on the same live
trajectory. Here the [1,684 full-width steps](results/four-attention-live-timing.json)
averaged **45.45 ms**, down from 50.02 ms. That leaves **1.70 ms**
to the target on this workload. Only 6,736 of 11,162 tokens came from
full batches. The last agent ran alone for 41.80 seconds. The earlier
vLLM run took a different path, so we use the fixed replay to compare
throughput between servers.

The [fixed](results/four-attention-audit.json) and
[live](results/four-attention-live-audit.json) audits read back
34,584,525,040 bytes. All 42,484 samples and observation checks passed.
The audit uses the original CUDA sampler, so it tests capture integrity
and consistency with that sampler.

## Why look at the trace writer?

[Tracing the original build](results/four-attention-profile.json) put
the mean GPU kernel time for attention at 18.14 ms across 48 visits.
This was a diagnostic run of 30 steps, starting at zero-based step 5 on
[the four saved streams](four-forks.md#why-random-prompts-looked-faster).
Nsight Systems 2025.3.2 traced individual CUDA graph nodes. The streams
matched the serial hashes. Tracing perturbs timing, so we use this run
to find expensive kernels and use the regular HTTP replay for speed.

| Kernel group | Mean per four-token step |
|---|---:|
| Input projections | 7.20 ms |
| Key scores and relative position | 4.58 ms |
| Output projection | 2.85 ms |
| Value mixing | 2.74 ms |
| Prepare, probabilities and gating | 0.77 ms |

Two findings guided the change.

1. The decoder passes independent cache addresses to the GPU. Selecting
   one with a runtime array index cost a **40-byte stack frame per thread**
   in preparation, scoring and value mixing. The new [attention code](../native/decode/attention.cu)
   selects from four fixed offsets. Every thread in a block makes the
   same choice. CUDA 13 on GB10 now reports zero stack bytes in all six
   sliding and full specializations. The projections, dot products,
   reductions and BF16 rounding are unchanged. We also tried grouping the
   value work across three heads, changing the score grid, varying loop
   unrolling and changing how packed projection weights are loaded.
2. Some GPU times varied with concurrent writes to the binary trace.
   In short trials, writing the raw payloads alone reproduced much of
   the slowdown. Computing only the summaries had a smaller effect.
   CPU and GPU share the Spark's memory. These timings cannot isolate
   page allocation, memory contention or device clock changes.

The optional [direct writer](direct_trace.py) uses one aligned scratch
buffer per reader and writes whole 4 KiB blocks to the local SSD with
Linux `O_DIRECT`. It carries at most 4,095 bytes into the next write,
pads the last block and truncates it to the exact length before returning
a receipt. Both modes keep every FP32 logit, three BF16 endpoints,
the sampled token and each JSON observation. The regular buffered
writer remains the default. Neither mode requests an `fsync` per token.
The switch affects the four-client benchmark adapter.

## Is 7.20 ms available in attention alone?

In the [prior timing probe](four-experts.md#where-the-time-goes-inside-a-full-step),
attention took 17.10 ms. Saving all 7.20 there would mean **9.90 ms**.
A simple bandwidth estimate explains why that is hard.

* Each visit projects 8,600 input-side rows and 2,304 output rows.
  Eight full-context visits add 64 tap rows apiece. The input width is
  2,304 and the output projection reads 3,072 features. Counting 385
  bytes per 256 packed BF16 weights gives **1.943 GB** per step, assuming
  no fallback tiles and a single read shared by all four clients.
* Each attended position costs 4,096 bytes for eight heads of 128 BF16
  keys and values. Count each once across three query heads. For a stream
  of length `n` at prediction index `i`, the 48 visits read
  `40 × min(n+i, 1024) + 8 × (n+i)` positions. Across all four streams
  at steps 5 through 304 this averages **1.040 GB** per step.

Streaming those 2.983 GB once at the [measured read rate](roofline.md)
takes **12.64 ms**. Moving them in 9.90 ms would require **301 GB/s**.
This is a working estimate. It assumes cold data, excludes intermediate
traffic and computation, and covers the four probe prompts. Cache hits
and the different sequence lengths in the HTTP replay can change it.

## Separating the kernel from the writer

The [crossed replay](roof/four_attention.py) runs four combinations on
the same four streams. It splits 320 predictions per stream into four
blocks of 80. Each combination starts from the same KV snapshots, IDs and
random generator states within a block. The launch order changes so each
combination runs once in each position. Every ordered pair occurs once
as consecutive trials within a block.

We recapture the four-lane graph and warm it for five steps before timing
each trial. This leaves **300 timed four-token steps per combination**.
The attention column sums the 48 GPU intervals. The decoder column times
the call that returns four checked payloads. Wall time includes sampling,
timing-marker readback, concurrent readers and file close. It excludes
prefill, snapshot restores and HTTP. The diagnostic library adds GPU
markers, so these are separate measurements from the full replay.

| Kernel | Binary writes | Attention | Decoder | Wall time per step |
|---|---|---:|---:|---:|
| Previous | Buffered | 16.45 ms | 50.31 ms | 51.21 ms |
| Updated | Buffered | 15.45 ms | 49.26 ms | 50.15 ms |
| Previous | Direct | 15.25 ms | 48.13 ms | 49.00 ms |
| Updated | Direct | **14.77 ms** | **47.36 ms** | **48.24 ms** |

With the updated kernel, switching to direct writes saved **1.91 ms**
of wall time per step. With direct writes, switching to the updated
kernel saved **0.76 ms**, including **0.49 ms** in attention. Each of
these comparisons favored the change in all four blocks. With the
buffered writer the kernel improved wall time in three blocks out of four.

These are conditional differences. The gains depend on the other setting.
Together the changes saved 2.97 ms per step in this diagnostic. The
first block was especially slow with the previous kernel and buffered
writes. The combined difference in the other blocks ranged from
1.65 to 2.30 ms. The main HTTP replay has its own timing above.

All 16 trials are in the [window results](results/four-attention-windows.json).
We compared the trace hashes within each block, then read back all
5,120 records from disk and checked the payloads against the original
serial stream hashes. The four blocks are consecutive parts of the same
trajectories. They are not independent samples.

## Whole-step traffic

The [new CUPTI run](results/four-attention-decode.json) used the regular
decoder with direct writes, on the same streams and windows as the
[previous run](results/four-projection-decode.json). Both counted
32 bytes per GPU L2 read miss and write sector. All 1,280 prediction
payloads matched the original serial hashes. These are separate runs
with counters enabled, without the per-layer timing markers.

| Per four-token step | Previous | Updated |
|---|---:|---:|
| L2 read misses | 9.579 GB | 9.573 GB |
| L2 writes | 1.898 GB | 0.677 GB |
| Decoder | 52.06 ms | 47.16 ms |
| Including sampling and readers | 53.01 ms | 47.98 ms |

Moving the same 10.250 GB of counted sectors in **43.75 ms** would
require **234.29 GB/s**. For scale, this Spark measured 235.96 GB/s on
streaming reads and 220.4 GB/s on copies counting both directions.
These calibrations cover different traffic patterns. L2 writes can
stay in cache, and the GPU counters exclude CPU and disk traffic. The
rate illustrates the pressure on bandwidth. The physical limit depends
on how much traffic actually reaches DRAM.

The first diagnostic launch resolved the ordinary decoder and stopped
before any trials. The first counter launch failed to allocate the CUDA
context after the readback. After advising Linux that the completed
capture files' cached pages were no longer needed, we reran the counter
pass. No recorded trials were dropped.

## Reproduce

The public summaries contain counts, timings and digests. From the
repository root run the following checks without a GPU.

```sh
python -m bench.roof.attention_report
python -m bench.report_four bench/results/four-attention.jsonl \
  --previous bench/results/four-projection.jsonl --baseline bench/results/four-vllm.jsonl
python -m bench.report_four bench/results/four-attention-live.jsonl \
  --live --baseline bench/results/four-live-vllm.jsonl
python -B -m unittest discover -s bench
```

The GPU work uses the [same private inputs and simulator](four.md#check-the-numbers).
Set `MODEL` and `WORK` to absolute paths and include the simulator
checkout on `PYTHONPATH` for the live run. Keep the fixtures and captures
private and supply fresh output paths. The live comparison also needs
the previous live folder. The tested kernel is `e7ac70c` and the
benchmark tools are at `2eb0717`. Use the same CUDA toolkit, C++ ABI
and weight layout for both attention libraries. The diagnostic target
loads a trusted local library and changes only the attention entry point
when recapturing the full batch graph. The regular decoder does not load
variants. Run the timing script by file path as shown so Python loads
the diagnostic package first. The SSD must support direct writes
aligned to 4 KiB.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
make -C native/decode -j4
make -C native/sampler
python -m bench.last_note "$WORK/fixture.json" "$WORK/replay.jsonl" \
  --candidate "$MODEL" --direct-trace
python -m bench.live_last_note "$WORK/live.json" "$WORK/live" \
  --candidate "$MODEL" --direct-trace
python -m bench.report_four "$WORK/replay.jsonl" --fixture "$WORK/fixture.json"
python -m bench.report_four "$WORK/live"
python -m bench.report_four "$WORK/replay.jsonl" --fixture "$WORK/fixture.json" --timing
python -m bench.report_four "$WORK/live" --timing
python -m bench.report_four "$WORK/live" --live --previous "$WORK/live-previous"

git show 7c19efc:native/decode/attention.cu > "$WORK/previous.cu"
make -C bench/roof four-attention PREVIOUS="$WORK/previous.cu"
PYTHONPATH="$PWD/bench/roof/build/four:$PWD" python bench/roof/four_attention.py \
  "$MODEL" "$WORK/fixture.json" bench/roof/build/previous_attention.so "$WORK/windows"
python -m bench.roof.attention_report "$WORK/windows/summary.json"

make -C bench/roof build/counters
ROOT=$PWD
cd bench/roof/build
PYTHONPATH="$ROOT" python ../four_decode.py "$MODEL" "$WORK/fixture.json" \
  "$WORK/counters" --counters user --direct-trace
```

The [counter instructions](four-experts.md#reproduce) cover systems where
the local CUPTI observer requires elevated permissions.
