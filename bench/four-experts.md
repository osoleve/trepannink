# Four clients at the expert bandwidth limit

See [the next replay](four-attention.md) for attention timings and the
effect of concurrent binary trace writes.

The question was whether a faster expert kernel could bring a four-token
step below **43.75 ms** on *The Last Note*. That was the break-even time
for [the previous replay](four-forks.md#what-if-prefill-were-free) if
everything else stayed fixed. **We got to 50.95 ms** with the full trace
running, down from 53.70 ms. Four clients still finish sooner on vLLM.

## Same weights, faster reads

With real four-stream activations, the **expert layers took 24.93 ms**
per four-token step, down from **26.60 ms**. The new schedule won all
six pairs. It read at **226.95 GB/s**, 96.2% of the [236.0 GB/s streaming
read calibration](roofline.md). This timer covers the expert sublayers
across all 48 visits. It excludes attention, the vocabulary projection,
sampling and observation.

![Six paired measurements of expert read bandwidth on a DGX Spark](results/four-experts.png)

| Median over six trials | Previous | New |
|---|---:|---:|
| Expert layers per step | 26.60 ms | 24.93 ms |
| Read misses | 212.71 GB/s | 226.95 GB/s |
| Writes | 8.53 GB/s | 9.12 GB/s |
| Read plus write traffic per step | 5.885 GB | 5.884 GB |
| Useful projection FLOPs per byte | 4.16 | 4.16 |
| Useful projection throughput | 0.92 TFLOP/s | 0.98 TFLOP/s |

[Raw windows](results/four-experts.jsonl) include the slow first trial.
We alternated execution order within each pair. Traffic is 32 bytes per
GPU L2 read-miss or write sector, measured with CUPTI in roughly 1 ms
bins. Writes have their own column because the reference is read-only.
The 236 GB/s figure comes from an earlier measurement on the same machine.
Useful work counts two FLOPs per multiply-add across
both projections, eight experts per token and four tokens per visit.
The time and bytes also include routing, activation and mixing.

### What changed

In four independent streams each expert receives at most four inputs.
The old grid launched 48 blocks for each strip of four output rows and
moved between different experts before advancing to the next strip.
The [new CUDA kernel](../native/decode/moe.cu) puts adjacent output rows
of the same expert next to one another in the work list. A block of
three warps handles three rows, one per warp. Each block advances by the
grid size until it exhausts the actual groups. The GPU reads the count
directly. The CPU can launch the same graph for every routing pattern.

At four inputs the grid falls from 27,648 to 10,922 blocks per
projection. Some blocks handle multiple strips. All slots still share a
weight read when they select the same expert. The dot products, BF16
rounding and mixing order stay the same. This applies to one through four
input rows in the row-major grouped path, including partially filled
batches. Larger batches and the transposed NVFP4 layout retain their
previous schedules.

### How we isolated the expert work

The [capture driver](roof/four_capture.py) took the four recorded prompts
from [the routing study](four-forks.md#why-random-prompts-looked-faster)
and regenerated all 320 predictions per stream. Their loop endpoints and
logits matched the saved stream hashes. Starting at zero-based step 5 we
kept every eighth prediction's pre-expert and post-expert states and
route IDs. That gives 40 sets of four inputs and 1,920 layer visits. They
averaged **24.34 distinct experts** per visit out of 32 selections.

The [replay](roof/four_project.cu) supplies each visit's actual input
and recomputes routing on the GPU. We warm up each graph once, time one
pass through all 40 sets with CUDA events and check every BF16 output
against serial execution after both passes. We tried different grid
sizes, traversal orders, warp counts and loop unrolling on subsets before
selecting the three-warp schedule. These six pairs describe the chosen
workload. They share inputs with the tuning trials.

## The full replay

| Four clients | Time | Generated tokens/s | Mean step when all four decode |
|---|---:|---:|---:|
| [vLLM](results/four-vllm.jsonl) | 436.46 s | 71.76 | Unmeasured |
| [Previous Trepannink](results/four-fork.jsonl) | 505.06 s | 62.02 | 53.70 ms |
| [New Trepannink](results/four-projection.jsonl) | 485.18 s | 64.56 | 50.95 ms |

The new schedule cut 19.89 seconds, a **4.10% throughput gain**.
It beat the previous build on 142 of 156 requests and reached 89.96%
of vLLM's throughput. We reran Trepannink once at `31eeb44` and used the
[previous same-host measurements](four-forks.md) for both baselines.
The release checkpoint ran at depth three with the full FP32 vocabulary
projection, CUDA sampling, NVFP4 prompt processing and both prefix
checkpoints. The existing vLLM service stayed resident.

The [worker clock](results/four-projection-timing.json) puts 351.27 s
in 6,894 four-way steps, 65.03 s in smaller steps, 59.95 s in prefill
and 8.93 s elsewhere. The four-way timer covers the lane call, including
copying and checking its output. The throughput clock also includes
sampling, HTTP, JSON observations and writing the raw traces. Readers
can work while the GPU processes the next tokens.

All 156 prompts hit the same cache lengths as before. **All 31,322
sampled IDs and their complete trace hashes matched.** We reused
315,896 of 366,223 input tokens. The [fixed replay](four.md#replaying-the-same-156-model-calls)
samples fresh outputs at recorded lengths, then supplies the next saved
input. All six tasks and both wordings are represented.

The remaining gap is **7.20 ms per full step** against the original
target. Recomputing break-even with this exact mix of widths gives
43.89 ms. Subtracting all prefill intervals leaves 425.23 s, 11.23 s
inside the vLLM time. To win entirely on prefill, we would have to hide
48.72 of 59.95 seconds, or about 81%. This arithmetic freezes the
schedule and ignores any transfer costs.

## Four live agents

| Server | Wall time | Generated tokens | Tools | Generated tokens/s |
|---|---:|---:|---:|---:|
| [vLLM](results/four-live-vllm.jsonl) | 131.14 s | 9,517 | 55 | 72.57 |
| [Previous Trepannink](results/four-fork-live.jsonl) | 197.46 s | 11,162 | 65 | 56.53 |
| [New Trepannink](results/four-projection-live.jsonl) | 195.19 s | 11,162 | 65 | 57.18 |

All 16 branches returned replies without errors. Each agent's actions
determined the next tool result and prompt. The two Trepannink runs
[matched on the entire sequence](results/four-projection-live-comparison.json)
of prompt IDs, seeds, generated IDs, cache hit lengths and trace hashes
across 69 requests. The earlier vLLM run followed a different path.

The live gain was 2.27 seconds. That's small enough that more runs
would help separate the effect from ordinary variation. With no replacement
work, Palm thread ran alone for the last 45.70 seconds. [Worker timings](results/four-projection-live-timing.json)
show 1,681 four-way steps averaging 50.02 ms, with 6,724 of 11,162
tokens generated at full width.

The [fixed](results/four-projection-audit.json) and
[live](results/four-projection-live-audit.json) audits replayed all
42,484 sampling decisions and recomputed the observations from the
saved logits and endpoints. All passed. The check uses the same sampler
and establishes internal consistency.

## How much time can faster reads still save?

The expert replay averaged 5.615 GB of distinct weight and scale bytes
per step. Reading them once at 235.96 GB/s would take **23.80 ms**. Against
24.93 ms measured, that leaves about **1.13 ms** if we only raise read
bandwidth to the calibration rate. This estimate assumes cold weights
and ignores everything else in the expert layer. It uses a different
sample of steps from the full replay. Closing a 7.20 ms gap would take a
further reduction in bytes or time elsewhere in the decoder.

We also [measured the whole decoder](roof/four_decode.py) on the four
recorded streams from the routing study. We kept all four active for
320 predictions each, ignoring early stops. We timed three windows of
100 steps starting at step 5, zero-based, and checked all 1,280 payloads
against the serial stream hashes. One run per build gave these means.

| Four clients | Decoder | Including sampling and readers | L2 read misses | L2 writes |
|---|---:|---:|---:|---:|
| [New expert schedule](results/four-projection-decode.json) | 52.06 ms | 53.01 ms | 9.579 GB | 1.898 GB |
| [Cache address experiment](results/four-grid-decode.json) | 52.88 ms | 53.89 ms | 9.580 GB | 0.640 GB |

The first clock surrounds `Lanes.step` including copies and output checks.
The second clock also covers CUDA sampling and the four capture readers.
We wait for pending writes at the end of each window. These timings
exclude prefill and HTTP. The counter windows cover the second clock.
L2 sectors measure GPU cache traffic. They do not tell us how many
writes reached DRAM.

The second build marked the by-value `LaneCaches lanes` parameters of
`prepare`, `lane_scores` and `vector_mix` and the `InkHistories caches`
parameter of `lane_history` as `const __grid_constant__`. The compiler
removed a 40-byte stack allocation per score thread. The L2 write count
fell by two thirds. We saw no speedup, so we left that change out.

### Where the time goes inside a full step

A [separate pass with GPU timestamps](results/four-stages-decode.json)
measured the same 300 steps with the new expert schedule. The diagnostic
build reads the existing per-layer timing markers after each full batch.
The extra marker kernels contribute to these means. All 1,280 predictions
again matched the serial payload hashes.

| Stage | Mean per four-token step |
|---|---:|
| Expert layers | 27.28 ms |
| Attention including projections | 17.10 ms |
| Final layer and vocabulary projection | 3.24 ms |
| Remaining work across the 48 visits | 3.04 ms |
| Embedding | 0.01 ms |
| **GPU intervals combined** | **50.66 ms** |

The surrounding lane call took 51.22 ms. Including sampling, readers
and marker readback brought it to 52.13 ms. The GPU sum uses unrounded
intervals. Attention is the biggest target outside the expert layers.

The 27.28 ms here and the 24.93 ms in the isolated replay measure
different workloads. This pass executes the intervening layers, visits
all 300 positions in the timing window and runs the readers. The replay
feeds saved inputs to the experts alone on 40 positions. Subtracting
those numbers would mix the effect of these changes.

## Reproduce

For the public results, run these from the repository root. Plotting
requires Matplotlib.

```sh
python -m bench.roof.four_report
python -m bench.roof.four_report --plot four-experts.png
python -m bench.report_four bench/results/four-projection.jsonl \
  --previous bench/results/four-fork.jsonl --baseline bench/results/four-vllm.jsonl
python -m bench.report_four bench/results/four-projection-live.jsonl \
  --baseline bench/results/four-live-vllm.jsonl --live
```

To rerun the GPU measurements use the [original study instructions](four.md#check-the-numbers)
and a fresh private work directory. The simulator and original prompts
are required to reproduce the study. Keep the fixture, intermediate
states, model outputs and captures local. Set `MODEL` and `WORK` to
absolute paths. These commands use the GB10 build and a local CUDA 13
toolkit. The measured decoder is `31eeb44`. Use this checkout for the
benchmark tools and the same kernel sources as that commit.

```sh
umask 077
ROOT=$PWD
NV=/usr/local/cuda/bin/nvcc
export OPENBLAS_NUM_THREADS=1
make -C native/decode -j4
make -C native/sampler
make -C bench/roof four-diagnostic build/counters
python -m bench.roof.four_capture "$MODEL" "$WORK/fixture.json" "$WORK/sample.npz"

# Compile the previous schedule with the same diagnostic wrapper.
git show 4c4909e:native/decode/moe.cu > "$WORK/before.cu"
"$NV" -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a \
  -DINK_SM121 -Inative/decode -Xcompiler=-fPIC -c "$WORK/before.cu" -o "$WORK/before.o"
"$NV" -O3 -std=c++17 -arch=sm_121 --shared -Xcompiler=-fPIC \
  bench/roof/four_project.cu "$WORK/before.o" -o "$WORK/before.so"

cd bench/roof/build
PYTHONPATH="$PWD/four" python ../four_replay.py "$MODEL" "$WORK/sample.npz" \
  "$WORK/before.so" ./four_project.so --rounds 1 --repeat 6 --counters user \
  > "$WORK/experts.jsonl"
PYTHONPATH="$ROOT" python ../four_decode.py "$MODEL" "$WORK/fixture.json" \
  "$WORK/whole" --counters user
PYTHONPATH="$PWD/four:$ROOT" python ../four_decode.py "$MODEL" "$WORK/fixture.json" \
  "$WORK/stages" --stages
cd "$ROOT"
# Compare two completed live runs using their original private receipts.
python -m bench.report_four "$WORK/live-c" --live --previous "$WORK/live-previous"
python -m bench.roof.four_report "$WORK/experts.jsonl"
```

If the driver restricts performance counters to administrators, the
existing `--counters sudo` mode runs only the locally built CUPTI observer
with `sudo -n`. Omit the counter flag to gather timings alone. The report
requires valid sector counts for each window. The diagnostic library
exposes weights to the local benchmark process and lives in its own build
directory. Use only trusted libraries built from the same source tree.
