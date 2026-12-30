# How often do we run the model twice for one prompt?

**71.02 generated tokens/s with full capture.** On the fixed four-client
replay, our fastest run took 441.05 seconds. That leaves 4.59 seconds
to catch the previous 436.46-second vLLM run. The biggest gain came
from processing prompts. Our four-way decode step still takes
47.27 ms against the 43.75 ms target.

Of the 156 model calls in our [fixed Last Note replay](four.md), **150**
had a prompt suffix of 1–31 tokens left over after processing full
32-token tiles. Those 2,747 tokens were only 5.5% of the uncached
prefill work by token count. Each suffix sent us through all 48 layer
visits again.

## Three runs on one Spark

We used Inkling 2 Mini release at depth three with four HTTP clients,
an FP32 head, row-major NVFP4 experts, a 2,048-token prefill window,
two checkpoint banks, [lossless key and scale packing](four-compact.md)
and direct trace writes. Each generated token has three observed loop
states, the full score vector and its sampled ID. Each run had its own
warm-ups. We timed from the first client start to the last finish.

* **Control** repeats the previous build with the reference server
  offline. In the live simulator we formatted the conversations locally
  with the release tokenizer. The [fixed replay](results/four-standalone-comparison.json)
  reproduced all 156 output and trace hashes. The [live digest](results/four-standalone-live-comparison.json)
  matched for all 69 turns, including prompt IDs, seeds, samples, cache
  boundaries and trace receipts.
* **Partial tiles** lets the wide pass finish the prompt. The last
  matrix tile reuses the last real input for out-of-range reads.
  Only real tokens participate in expert dispatch and cache updates.
  Short prompts of at most 32 tokens keep their previous path.
* **Bounded attention** also sizes the full-attention work for a
  continuation to its last live position. At the reserved capacity of
  8,448, the scratch space holds 128 partial sums per head, spread
  over 17 chunks of 512 positions per query. That leaves room for
  seven simultaneous queries. At 2,048 live positions, 32 queries
  fit and we can use the tensor core kernel that needs at least 16.
  The KV addresses and capacity stay fixed. A CUDA graph captured with
  a short history would have the wrong stride for a longer one, so
  we launch those continuations directly.

## Fixed prompts and lengths

| Build | Prompt processing | Four-way step | Total | Tokens/s |
|---|---:|---:|---:|---:|
| [Earlier vLLM](results/four-vllm.jsonl) | — | — | 436.46 s | 71.76 |
| [Control](results/four-standalone.jsonl) | 58.69 s | 47.39 ms | 454.84 s | 68.86 |
| [Partial tiles](results/four-partial.jsonl) | 48.05 s | 47.34 ms | 443.13 s | 70.68 |
| [Bounded attention](results/four-bounded.jsonl) | 46.29 s | 47.27 ms | 441.05 s | 71.02 |

All four runs replayed the same 12 cases with identical prompts,
seeds and response lengths across 156 requests. Each produced
31,322 tokens. The historical vLLM
run used ordinary completions on this Spark without our observations.
These are single runs. We ran short CPU checks and low-priority
compilation during development. No other model ran on the GPU during
the new timings. The remaining gap is about 1%, small enough that
we'd want interleaved repeats before calling a win.

The [final worker timings](results/four-bounded-timing.json) show
6,894 four-way steps. Holding all other costs fixed, saving another
0.67 ms per step would close the end-to-end gap. Getting to 43.75 ms
would require saving 3.52 ms per step. The new code cut prompt
processing by 21.1% while leaving decode essentially flat.

One request [reused 41 fewer tokens](results/four-bounded-comparison.json)
than the control did. The previous reply differed from the text
in the next recorded prompt. The cache correctly fell back from the
consumed reply at position 1,712 to the saved prompt at 1,671.
We keep that cost in the wall time.

Kit suggested [replaying the fork in opposite orders](roof/four_rewind.py).
We reconstructed the previous prompt cold, respecting its original
prefill boundaries. Two of the four lanes consumed the recorded
41-token replies in opposite orders, with a restore between them.
For each arithmetic setting, each reply reproduced the same payloads
in either order and the original branch matched its recorded bytes.

We then reconstructed the next request both warm and cold. All eight
checked predictions matched the recorded logits and loop states byte
for byte under [control](results/four-bounded-rewind-control.json)
and [bounded](results/four-bounded-rewind-bounded.json) arithmetic.
The full consumed prefix matched only in the control. That accounts
for the 41-token change in this example.

## Live tools

The same four initial cases ran in the simulator with independent
neutral, source and direct follow-ups. The model's tool choices
determine the next prompts. Every run ended with 16 replies and zero
reported errors. The workload changed substantially.

| Build | Requests | Tool calls | Generated | Four-way step | Seconds | Tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| [Control](results/four-standalone-live.jsonl) | 69 | 65 | 11,162 | 44.94 ms | 178.32 | 62.60 |
| [Partial tiles](results/four-partial-live.jsonl) | 83 | 77 | 13,591 | 45.01 ms | 207.12 | 65.62 |
| [Bounded attention](results/four-bounded-live.jsonl) | 81 | 79 | 12,405 | 45.10 ms | 191.76 | 64.69 |

Use the fixed run for comparing speed. The CUDA sampler reproduced
all 31,322 [fixed](results/four-bounded-audit.json) and 12,405
[live](results/four-bounded-live-audit.json) samples from the final
build's captures. That checks recording and replay within a run.

## How much of a step goes to long histories?

We can match [the GPU worker's clock](roof/four_context.py) to HTTP
requests even though the client log starts at zero. The first measured
GPU interval follows the first HTTP start and the last interval precedes
the last response. That bounds the clock offset to within 7.8 ms
in the control. A four-wide step tells us all four clients were
decoding. We keep a step only if the same four requests span it for
every possible offset.

For each request, earlier four-wide steps give a lower bound on how
many tokens it has generated. Its final length and later four-wide steps
give an upper bound. We average the four context lengths, including
the current input, and assign a bin only when both bounds agree.

| Mean tokens per lane | Control steps | Mean step |
|---|---:|---:|
| Up to 1,024 | 136 | 43.84 ms |
| 1,025–2,048 | 425 | 45.67 ms |
| 2,049–3,072 | 1,696 | 47.00 ms |
| 3,073–4,096 | 3,041 | 47.66 ms |
| 4,097–5,120 | 1,468 | 48.10 ms |
| Uncertain | 90 | 47.43 ms |

Over 65% of the [control's full steps](results/four-standalone-context.json)
landed above 3,072 tokens per lane. The
[partial-tile run](results/four-partial-context.json) also spent about
47.6–47.9 ms in the two longest bins. The [bounded run](results/four-bounded-context.json)
took 47.54 and 47.83 ms there. This is descriptive. Task,
expert routing and the number of generated tokens all vary with
history length. It does explain why timing the start of four short
streams is a poor predictor of an entire rollout.

## What changed in the predictions?

The new modes change prefill arithmetic. A suffix can now use NVFP4
projections, and changing the attention tile size can change reductions.
The cached key representation and the decode kernels are unchanged.
We kept this opt-in. Record the setting and build when forking a study.

For each fixed prompt with matching cache boundaries we compared
the first prediction with the control.
Both sides saw the same token IDs, cached length, seed and random draw.
Total variation is half the sum of absolute differences between the two
softmax distributions at unit temperature over the complete vocabulary.
The sampled token uses the actual experiment settings, temperature 0.65
and top-p 0.95. Once a token differs, the remaining predictions can see
different text. Neither build serves as a ground truth for model quality.

Every request started with the same message opener. The partial-tile
run matched the control's first sample **156 times out of 156** and
the whole response **19 times out of 156**. We followed the two
[captures](roof/prompt_delta.py) up to and including the first
different sample, checking prefix digests and random draws at every
step. Of the 137 responses that split, the median shared prefix was
15 tokens. At the split both builds still ranked the same token first
in 64 cases. Median total variation at that point was 0.109.
These are [statistics conditioned on a split](results/four-partial-delta.json).
They describe the decisions where sampling diverged. Most other
positions are missing from this statistic.

After excluding the one different cache boundary, the
[bounded run](results/four-bounded-delta.json) had 155 matched
requests, 155 identical first draws and 21 identical responses.
The other 134 diverged after a median of 11 tokens. At that point
67 still agreed on the highest scoring token and the median total
variation was 0.107. Keep a run on one build when investigating a
specific decision. The same seed alone will not reconstruct it.

### Where two samples part ways

![The control samples rank two and the bounded build samples rank one with the same random number.](results/four-bounded-example.svg)

Dot suggested drawing the fork at the sampled token. This is the
[first split in case order](results/four-bounded-example.json)
where both samplers kept exactly two tokens, in the same order.
After temperature and top-p, the first token had 80.65% of the
probability mass in the control and 92.87% in the bounded run.
The same draw, 0.9152, landed on different sides. The diagram uses
ranks to keep the underlying text private.

### An independent numerical check

We also ran the [20 numerical fixtures](compute.md#how-much-did-the-math-change)
on the final binary with both settings. The comparison uses a saved
scalar reference and 11 decisions per prompt with the intervening
tokens fixed. Each row summarizes 220 decisions. Incremental mode
leaves the final input token for decode, as the four-client replay does.

| Mode | Different top choices, incremental | Mean total variation | Different top choices, direct | Restored vs fresh incremental |
|---|---:|---:|---:|---:|
| [Control](results/four-bounded-math-control.jsonl) | 5 | 0.03812 | 6 | 20/20 exact |
| [Partial tiles with bounded attention](results/four-bounded-math-bounded.jsonl) | 7 | 0.03835 | 6 | 20/20 exact |

The largest incremental distance was 0.292 in both runs. These
fixtures check numerical differences and cache restoration. They
cannot establish whether a behavioral effect survives the change.

## What to measure next

Woz suggested testing shared KV reads by context length. The decoder
already shares a key across three query heads. Previous short trials
of [grouped values](four-attention.md) and [shared value unpacking](four-compact.md)
didn't establish a win. A focused repeat on 4–5K histories should
compare full observations and report the short-context cost separately.
Nell suggested logging memory pressure, writer backlog, clocks and
temperature together. We don't have a continuous log of those signals
for this comparison, so we can't attribute the full slope to KV traffic.

## Reproducing the measurements

Run `python -m bench.roof.partial_report` at the repo root to check
the public timing, receipt and audit summaries. The raw prompts,
trajectories, scores and binary traces stay private. For a device run
use the [original setup](four.md#check-the-numbers), a fresh private
output directory and the saved fixture and live plan. Allow at least
40 GB per run, with extra space for longer live generations. A new
simulator trajectory can take a different number of turns.

For the standalone control, build the native library at `347685e`
and use the current Python harness without `--partial-tiles`. For
the tail change alone, use the native library at `969b7a3`. The
commands below use the final build and both optimizations. Use a
clean build directory for each native version. Set `CONTROL` to
the directory containing the control's fixed run and capture files.
Use the [saved scalar reference](compute.md#how-much-did-the-math-change)
for the last two commands.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
make -C native/decode -j4
python native/decode/attention_test.py
TREPANNINK_FOUR_MODEL="$MODEL" python -m unittest discover -s tests -p test_lanes.py -k partial_tile_device
python -m bench.last_note "$FIXTURE" "$WORK/fixed.jsonl" --candidate "$MODEL" \
  --compact-decode --direct-trace --partial-tiles
python -m bench.live_last_note "$PLAN" "$WORK/live" --candidate "$MODEL" \
  --compact-decode --direct-trace --partial-tiles --standalone
python -m bench.report_four "$WORK/fixed.jsonl" --fixture "$FIXTURE"
python -m bench.report_four "$WORK/live"
python -m bench.report_four "$WORK/fixed.jsonl" --fixture "$FIXTURE" --timing
python -m bench.report_four "$WORK/live" --timing
python -m bench.report_four "$WORK/fixed.jsonl" --previous "$CONTROL/fixed.jsonl"
python -m bench.report_four "$WORK/live" --live --previous "$CONTROL/live"
python -m bench.roof.prompt_delta "$CONTROL/fixed.jsonl" "$WORK/fixed.jsonl"
python -m bench.roof.prompt_delta "$CONTROL/fixed.jsonl" "$WORK/fixed.jsonl" --example
python -m bench.roof.four_context "$WORK/fixed.jsonl"
python -m bench.roof.four_rewind "$MODEL" "$FIXTURE" "$CONTROL/fixed.jsonl" "$WORK/fixed.jsonl"
python -m bench.roof.four_rewind "$MODEL" "$FIXTURE" "$CONTROL/fixed.jsonl" "$WORK/fixed.jsonl" --partial-tiles
python -m bench.check_windows "$MODEL" "$REFERENCE" --nvfp4-prefill --row-major
python -m bench.check_windows "$MODEL" "$REFERENCE" --nvfp4-prefill --row-major --partial-tiles
```

The Python switch is `Decoder(..., partial_tiles=True)` with wide
NVFP4 prefill and tensor attention. The standalone switch only changes
the candidate's live benchmark. It uses the local formatter and skips
the reference server's traffic counters. The original mode still
checks those counters for paired serving tests.
