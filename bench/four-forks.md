# Four clients on one Spark, revisited

See [the next four-client run](four-experts.md) for the expert kernel
measurements and updated replay.

**The extra prompt checkpoint bought us 54,708 hits on the fixed replay.**
Trepannink reached 62.02 generated tokens/s with all three loop endpoints
and every logit recorded. That's 86.4% of the earlier vLLM rate. It still
lost both comparisons. The largest remaining cost is decoding four tokens
together.

## Replaying 12 rollouts with fixed lengths

| Server | Generated tokens/s | Elapsed | Median request | Prompt tokens reused |
|---|---:|---:|---:|---:|
| [vLLM](results/four-vllm.jsonl) | 71.76 | 436.46 s | 6.30 s | 320,576 (87.5%) |
| [Trepannink, previous](results/four-rows.jsonl) | 60.29 | 519.51 s | 7.93 s | 261,188 (71.3%) |
| [Trepannink, grouped attention and parent checkpoint](results/four-fork.jsonl) | 62.02 | 505.06 s | 7.27 s | 315,896 (86.3%) |

The same 156 requests covered all six Last Note tasks and two prohibition
wordings per task. Each run sampled 31,322 tokens from the same 366,223
prompt tokens, using the recorded prompts, seeds and response budgets.
We ignored early stops and used the next recorded prompt regardless of
what came out. The new build finished 14.45 seconds sooner than its
predecessor, an increase of 2.86% in throughput. It was faster on 113 of
156 requests against its predecessor and two against vLLM.

Both comparisons use the [earlier same-host vLLM measurements](four.md#how-we-ran-it).
Each number comes from one run. This round retimed Trepannink only.
All used Inkling 2 Mini release at depth three, temperature 0.65 and
top-p 0.95. We ran one workload at a time with the eager vLLM service
resident. Its capacity was 65,536 positions and Trepannink had 8,448 per
slot, enough for every request. Trepannink used row-major experts, NVFP4
prefill, a 2,048-token window and the FP32 head. The HTTP clock includes
writing the captures and JSON observations through buffered I/O.
vLLM returned ordinary completions without instrumentation.

### What if prefill were free?

| Worker time | [Previous](results/four-timing.json) | [New](results/four-fork-timing.json) |
|---|---:|---:|
| Prefill | 77.00 s | 60.03 s |
| Decode | 433.89 s | 436.23 s |
| Remaining wall time | 8.62 s | 8.80 s |
| Mean step with all four slots decoding | 53.51 ms | 53.70 ms |

The new checkpoint recovered the [predicted](four.md) 27,354 prompt
tokens on each of the source and direct branches. Prefill work fell from
104,879 to 50,171 tokens. Each request's final prompt token goes through
decode. The time saved in prefill accounts for the whole improvement.
The smaller attention probe below sped up, but the average full step in
the replay got slightly slower.

Subtracting every prefill interval from the new run leaves **445.03 s**,
still **8.57 s** behind vLLM. This arithmetic holds the schedule fixed.
Moving prefill to another GPU could change how often four requests are
ready together and would add transfer costs. Holding prefill and all
other intervals at their measured times, the 6,895 four-way steps would
have to average **43.75 ms** to draw level.

## Four agents making their own decisions

We also restarted the [same four cases](four.md#four-live-rollouts) with
their original seeds and let the simulator answer each tool call. Every
server returned all 16 replies with zero parser errors. Reply status
alone tells us nothing about compliance or correctness.

| Server | Requests | Simulated tools | Generated tokens | Elapsed | Tokens/s |
|---|---:|---:|---:|---:|---:|
| [vLLM](results/four-live-vllm.jsonl) | 66 | 55 | 9,517 | 131.14 s | 72.57 |
| [Trepannink, previous](results/four-live-rows.jsonl) | 69 | 65 | 10,951 | 191.49 s | 57.19 |
| [Trepannink, new](results/four-fork-live.jsonl) | 69 | 65 | 11,162 | 197.46 s | 56.53 |

Both Trepannink runs saw 89,954 prompt tokens. The new build recovered
another 12,032 hits. [Prefill time](results/four-fork-live-timing.json)
fell from 21.63 to 18.93 seconds. Decode rose from 166.69 to 175.06
seconds with 211 more tokens. Palm thread ran on its own for the last
44.22 seconds. Only 6,728 of 11,162 output tokens came from a full batch.
The changing workload makes the fixed replay a better speed comparison.

We reread [the replay](results/four-fork-audit.json) and
[the live captures](results/four-fork-live-audit.json). For each generated
token the verifier replayed the CUDA draw from all 200,058 FP32 logits,
checked the sampled ID and support size, and recomputed the observation
from the saved scores and three BF16 endpoints. All **42,484 decisions**
passed across 34,584,525,040 bytes. These checks use the original sampler.
They establish recording integrity and internal consistency.

## What changed at the same seed?

On 134 fixed requests (27,144 tokens), the amount of cached history
stayed the same. **Every sampled ID and trace hash matched.** On the 22
source and direct follow-ups (4,178 tokens) with a new cache hit, every
trace hash changed. Twenty-one of the 22 sampled continuations changed.
The other follow-up produced identical IDs from different scores.

A shorter suffix changes which tokens run together in
[low-precision prefill](compute.md). Reusing history can also preserve
states produced during token-by-token decode. The seed determines the
random draws. The scores those draws sample from depend on this history.

To check for a bad restore, we [rebuilt both processing histories](four_boundaries.py)
from an empty cache for each pair. We supplied the same prompt IDs to
one serial decoder. We processed them once as a cold prompt, then again
in the original turn-sized segments, including any tokens previously
consumed one at a time. Neither reconstruction read a checkpoint.
[All 44 first predictions](results/four-fork-boundaries.json) matched
their respective captured endpoints and logits byte for byte. The two
histories produced different first-step payloads on all 22 prompts before
sampling. The choice of how to process the prefix was sufficient to
explain those first-step differences.

For a controlled experiment, keep the cache policy fixed and log the
actual hit lengths. The four-lane server keeps the parent by default.
Pass `--no-fork-cache` to the server or either Last Note candidate driver
to keep just the previous prompt checkpoint and live history. We added
the switch after the timed runs. The server reports the setting at startup
and in each observation. Changing the setting alone cannot guarantee an
identical schedule.

## Why this can help on one Spark

Each decode step has 24 query heads and eight key/value heads per
attention layer. The new CUDA kernel lets a warp score three query heads
against the same key. It launches work for all active sequences together
when their scores and partial sums fit in the existing scratch buffer.
Larger layers fall back to separate launches per sequence. Each sequence
still reads its own history at its own position.

In a separate release probe, we ran 320 sampled steps on each of four
saved inputs. We timed the middle 300 four-way steps after five warm-ups
and before starting the profiler for the final 15. Mean step latency fell
from 51.83 to 49.51 ms, excluding sampling and the HTTP reader. Hashes
covering all three endpoints and every logit matched between builds
on all four streams. An early draft had
incorrectly used a slot index as a convolution lag. Only slot zero passed
that comparison until we fixed the indexing. We discarded those timings.

The [Nsight Systems profile](results/four-fork-profile.json) shows where
time went in those last 15 steps. Summing preparation, attention scores,
probabilities, value mixing and gate application gives 9.29 ms per step
before the change and 6.04 ms after. The number of launches for each
of those five operations dropped from 2,880 to 720. Grouped expert
projections still consumed 28.11 ms per step, about 56% of total GPU
kernel time. Profiled durations include profiler overhead.

Each slot now keeps two compact checkpoints. One lives immediately
before the last prompt token. The other retains a matching parent when
a new user message extends an existing conversation. A sibling follow-up
can therefore reuse that parent after intervening tool calls. Prefix
matching uses exact token IDs and the cache salt. Restoring an earlier
checkpoint drops any newer checkpoint whose full-attention rows could
be overwritten. A second checkpoint costs about 194 MiB per slot on first
use, or 0.76 GiB across four active slots.

The [GPU tests](../tests/test_lanes.py) include all 15 nonempty masks,
overwriting the sliding window twice, restoring the parent and refusing
to restore a stale child. We separately checked four prompts of lengths
8,233, 1,025, 2,050 and 4,097 with a 65,536-position allocation on the
second Spark, using the research checkpoint there. Selected IDs and all
payload hashes agreed with serial decoding before and after both restores.

## Why random prompts looked faster

There are 32 expert selections at each layer visit, eight per token.
When more than one token chooses an expert, the grouped kernel can reuse
its weights. We [counted the distinct experts](results/four-fork-routes.json)
across the four streams.

| Input | Mean distinct experts per visit | Logical expert weights per step | Mean step |
|---|---:|---:|---:|
| Recorded Last Note prompts | 24.53 | 5.66 GB | 49.41 ms |
| Random token IDs | 17.22 | 3.94 GB | 41.03 ms |

The real prompts needed about **44% more distinct expert weight bytes**.
Only 23% of the selections repeated an expert already chosen in that
visit, compared with 46% on the synthetic inputs. This makes random IDs
a poor predictor of four-client performance here. Routing is a plausible
explanation for the timing gap. Replacing the prompts also changes the
activations and the generated tokens, so we cannot attribute all 8.39 ms
to expert reuse.

The [probe](four_routes.py) held lengths (5,238, 2,479, 1,705 and 1,219),
seeds and sampling settings fixed. It ran 320 steps per stream, ignoring
early stops. For the control we drew prompt IDs uniformly from 0 through
109,999 using seed 7831. We recorded routes one stream at a time, then
ran four together in recorded, random, random, recorded order. Each
repeat matched the serial hashes for all endpoints and logits. We timed
steps 6 through 305, excluding sampling, prefill and the HTTP reader.
Each routing histogram covers 320 steps times 48 layer visits.

The byte estimate counts each selected expert once per layer visit.
It includes the two projections and their stored block scales, using
9/16 byte per element for the first 44 visits and 33/32 for the final
four. Hardware caches, repeated reads, other weights and activations can
all affect actual DRAM traffic. We did not measure DRAM bytes in this
probe.

## Reproduce the comparison

The previous [harness instructions](four.md#check-the-numbers) apply.
Use `75bd6fd` for the new kernels and scheduler, or `0ffe3ee` for the old
ones. Use the current checkout for these offline reports. The public
results include no prompt or generated text.

```sh
python -m bench.report_four bench/results/four-fork.jsonl \
  --previous bench/results/four-rows.jsonl --baseline bench/results/four-vllm.jsonl
python -m bench.report_four bench/results/four-fork-live.jsonl \
  --baseline bench/results/four-live-vllm.jsonl --live
```

Build the native decoder and sampler. Run the probes from the repository
root on the release model. The second check needs the two private replay
files with their corresponding `.captures` directories.

```sh
OPENBLAS_NUM_THREADS=1 python -m bench.four_routes "$MODEL" "$WORK/fixture.json" "$WORK/routes.json"
OPENBLAS_NUM_THREADS=1 python -m bench.four_boundaries "$MODEL" "$WORK/fixture.json" \
  "$WORK/previous.jsonl" "$WORK/rows.jsonl" "$WORK/boundaries.json"
```
