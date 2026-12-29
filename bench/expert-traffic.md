# When does Trepannink deliver the first token sooner?

29 December 2026 · DGX Spark · Inkling 2 Mini release · Three passes · One client

**On short cold counting prompts, yes. On our original 14-token prompt,
vLLM still wins.** Grouping expert work more tightly brought the median
on that prompt from [98.35 ms](first-token.md) to **82.85 ms**. That
saves 15.50 ms, or 15.8%, across separate runs. The vLLM median this time
was **63.28 ms**. Each service was already running. Cold means zero
cached input tokens.

## Original test, 24 pairs per workload

The client clock starts before opening a loopback HTTP connection and
stops when it parses the first generated ID. This can precede visible
text. Each pair runs serially with the order reversed every other pair.
We discard one warm-up per service per case, check cache counters and
require identical prompt and continuation IDs in every trial.

| Prompt | Trepannink median | vLLM median | Trepannink faster | Trepannink / vLLM tokens per second |
|---|---:|---:|---:|---:|
| Counting, 14 cold IDs → 48 | 82.85 ms | 63.28 ms | 3/24 | 40.42 / 36.23 |
| Lookup, 128 cached + 6 new → 31 | 52.89 ms | 61.29 ms | 24/24 | 40.36 / 35.90 |

Throughput includes the whole request through completion and trace drain.
The paired median first-token gap was 19.50 ms in vLLM's favor for counting
and 8.36 ms in Trepannink's favor for lookup. The three counting wins
occurred in a run with a long vLLM tail. First-token p95s were 89.57 and
108.36 ms respectively on counting. A sample of 24 is small for tail claims.

The [paired data](results/expert-pairs.jsonl) and [audit](results/expert-audit.json)
cover 1,896 timed native predictions and 1,543,457,760 bytes. The hashes
of both streams match the [previous build](results/first-token-audit.json).
Each predicted token carries all three loop endpoints, the full FP32
score vector and its ID. The reader reduces and writes each record before
emitting the corresponding token. This measures standard observation.
It excludes optional debug dumps of every layer.

## How short is short?

First we swept prefixes of two fixed texts with **one** output token.
We shuffled the 24 prompt shapes each round with a fixed seed and balanced
the service order within each shape. Here are selected medians for 12 pairs
per cell. The [288 raw pairs](results/cold-sweep.jsonl) include every shape.

| Cold IDs | Counting, native / vLLM in ms | Prose, native / vLLM in ms |
|---:|---:|---:|
| 1 | 28.68 / 38.21 | 28.73 / 38.06 |
| 4 | 43.09 / 48.72 | 44.75 / 49.70 |
| 6 | 50.08 / 51.20 | 51.87 / 54.86 |
| 8 | 56.19 / 53.60 | 58.09 / 57.46 |
| 9 | 67.45 / 54.53 | 72.46 / 61.02 |
| 14 | 83.00 / 56.14 | 89.24 / 68.31 |
| 16 | 90.25 / 57.41 | 96.66 / 70.01 |
| 17 | 104.28 / 60.13 | 108.35 / 72.81 |

The models picked the same first ID in 276 of 288 pairs. All 12 mismatches
were on the two-token prose prefix. We kept them in the sweep. The steps
at 9 and 17 align with the start of another eight-row attention tile.
That gives us a concrete place to profile next.

We then chose five and eight IDs for a **follow-up** with full 48-token
continuations. Both prompts end on commas in the same counting sequence.
We repeated the original cases alongside them. The timing window and
native binary were unchanged. These exploratory results are separate from
the 24-pair test above.

| Prompt | Trepannink median | vLLM median | Trepannink faster |
|---|---:|---:|---:|
| `1, 2,` | 45.74 ms | 60.66 ms | 12/12 |
| `1, 2, 3,` | 55.83 ms | 59.63 ms | 11/12 |
| Original 14 cold IDs | 82.92 ms | 59.38 ms | 0/12 |
| Cached lookup | 53.46 ms | 61.38 ms | 10/12 |

The eight-ID result flips between runs. Native medians are within 0.4 ms
there, while vLLM moves by about 6 ms. The runs differ in time, case order
and output length, so we cannot attribute the flip to a single cause.
The [second run](results/expert-short-pairs.jsonl) also passed the
[full capture audit](results/expert-short-audit.json) for all 2,100 timed
native predictions.

## Where did the time go?

On the 14-token prompt, eight selected experts per token over 48 visits
give 5,376 slots. Only 1,234 distinct expert and visit combinations occur.
451 of those occur more than four times. With groups of up to four, we
process 1,962 groups. Reading both packed matrices and their block scales
once per group would cost 9.43 GB, versus 5.96 GB once per occupied
expert per visit. These are **logical byte counts**. Actual memory traffic
depends on cache behavior and was not measured.

The new schedule reserves adjacent groups for each expert and sweeps
the same four output rows across groups. This gives groups another
opportunity to reuse those weights. We kept four slots per group, gave
three-slot groups an exact path and fully unrolled the inner dot loop.
Eight slots reduced estimated reads but made the measured kernel slower.
The native attention projections now use four warps per block for three
or more inputs. Token order, attention history and expert mixing order
stay unchanged.

On a second Spark we captured each serial input to the expert block and
replayed the 48 blocks in a CUDA graph, including routing, both projections
and mixing. Every final replay output matched the serial BF16 reference
at every visit. These are isolated GPU timings, separate from the client
timings above.

| Input block | Previous expert median | New expert median |
|---|---:|---:|
| Counting, 14 | 57.64 ms | 46.72 ms |
| Lookup suffix, 6 | 32.48 ms | 29.52 ms |
| First 32 lookup IDs | 135.51 ms | 105.65 ms |
| Prose, 18 | 79.28 ms | 63.54 ms |

[Replay samples and counts](results/expert-replay.json) contain two sets
of seven CUDA event times per build, rounded to 0.01 ms. We used two
warm-ups per set and pooled the 14 times for each median. We tried
several schedules on these same inputs. The published replay utility
runs one build at a time. The development harness also allowed swapping
kernels against the same resident weights.

## Limits and checks

Both services ran on one GB10 for each HTTP comparison. The vLLM service
used eager execution and quantized expert activations with no equivalent
trace. The native side used BF16 expert activations and the minimal
single-client streaming fixture with a smaller context allocation.
Different servers, a prefilled tool lead-in, repeated synthetic prompts and
warm CUDA graphs all limit generalization. No tool was executed.

The [broader validation](results/validation.jsonl) reproduced the same
four records, including the existing prose and lookup numerical failures.
Exact continuations on these fixtures do not establish model-wide parity.
The [synthetic expert test](../native/decode/moe_test.md) passed CUDA
memcheck and synccheck for both weight formats. Block and lane tests
also passed, including cache forks across the 1,024-position wrap.

## Reproduce

Rescore the paired streams on CPU. See [the original setup](release-results.md#scope-and-replay)
for model and server prerequisites. With a normal build, the traffic
diagnostic requires the release checkpoint. Set `PORT` and `BUILD` to
your local baseline port and build label.

```sh
python bench/score.py bench/results/expert-pairs.jsonl
python bench/score.py bench/results/expert-short-pairs.jsonl
python -m bench.expert_traffic "$MODEL"
python -m bench.cold_sweep "$MODEL" sweep --port "$PORT" --baseline-build "$BUILD"
python -m bench.matched "$MODEL" paired --port "$PORT" --baseline-build "$BUILD" \
  --revision "$REVISION" --host "$LABEL" --repeats 24
python -m bench.audit_pairs "$MODEL" paired
python -m bench.matched "$MODEL" extended --port "$PORT" --baseline-build "$BUILD" \
  --revision "$REVISION" --host "$LABEL" --repeats 12 --include-short
python -m bench.audit_pairs "$MODEL" extended
```

The first plan pins the timing scripts from `309f992`. The second pins
the addition of `--include-short`. Both plans use the same native binary.
To time expert blocks alone, build the diagnostic in a fresh disposable
tree. It substitutes a test translation unit and leaves the serving build
untouched. To repeat with the older kernels, restore `native/decode/moe.cu`
and `native/decode/attention.cu` from `309f992` in a second fresh tree
before compiling.

```sh
dir=$(mktemp -d)
git archive HEAD native trepannink bench | tar -x -C "$dir"
cd "$dir"
make -C native/decode -j3 CU="../../bench/expert_replay.cu moe.cu attention.cu residual.cu ../head/inkhead.cu ../inktrace.cu"
python -m bench.expert_traffic "$MODEL" --replay
```
