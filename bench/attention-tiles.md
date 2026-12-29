# Sharing attention weights across prompt positions

29 December 2026 · Inkling 2 Mini release · Three passes · One GB10 per measurement

**Long prefill got about 10–11% faster. vLLM still delivers the first
token sooner on the 14-token cold prompt, and its lead grows substantially
on long inputs.** The [previous attention schedule](expert-traffic.md)
launched a new set of projections every eight positions.

## Original matched continuations

The clock starts before opening a loopback HTTP connection and stops on
the first parsed generated ID. A cold request has no reused input IDs.
Both processes and graph shapes are warm. Each pair is serialized, with
the order reversed on alternate trials. The prior build ran at a different
time. Only the new build and vLLM were paired here.

| Prompt | Prior native median | New native median | vLLM median | Native first |
|---|---:|---:|---:|---:|
| Count, 14 cold IDs → 48 | 82.85 ms | 76.78 ms | 67.05 ms | 2/24 |
| Lookup, 128 cached + 6 new → 31 | 52.89 ms | 52.05 ms | 60.45 ms | 22/24 |

The median paired gap on counting was 9.55 ms in vLLM's favor. Through
the last token and trace drain, Trepannink produced 41.31 and 40.89 IDs/s
respectively, versus 36.48 and 36.17 for vLLM. The full warm lookup
includes a supplied tool lead-in. No tool is executed.

All 1,896 timed native predictions passed the [capture audit](results/attention-audit.json).
The complete trace hashes match the [earlier run](results/expert-audit.json).
The [raw timings](results/attention-pairs.jsonl) preserve the request order,
prefix lengths and binary identifiers. Native observation includes the
three loop endpoints, FP32 score vector and token ID for each prediction.
The reader reduces and writes each record before sending its token.

## Long prompts

**Prompt processing only.** We timed synchronized native prefill on the
same Spark before and after the change. Fixed synthetic IDs, one warm-up
at each length, five timed runs apiece, alternating length order. Capacity
was 2,049. Each repetition resets the sequence, then measures the prompt
through the last block's final norm. This excludes reset, the output head,
the trace reader and HTTP. An untimed extra ID checks the resulting state.

| Prompt | Previous median | Current median | Previous IDs/s | Current IDs/s | Throughput gain |
|---|---:|---:|---:|---:|---:|
| pp1024 | 5.529 s | 4.963 s | 185.2 | 206.3 | 11.4% |
| pp2048 | 11.434 s | 10.371 s | 179.1 | 197.5 | 10.3% |

The [before](results/prefill-before.jsonl) and [after](results/prefill-after.jsonl)
probe IDs and payload hashes match across every repetition. The comparison
is sequential across builds and can include thermal and clock variation.
The [long test](../tests/test_long_prefill.py) also compares the decision,
a rewind after changing the last token and a subsequent extension against
single-token processing at both lengths.

**First token over HTTP.** We also measured those same prompts against
vLLM with one generated ID, four pairs per length, balancing service order.
Both sides start with zero prefix hits. The fixture saves a fresh prefix
in 64-token increments before predicting on its tail. These times include
that work. The [long-request stream](results/attention-long.jsonl) includes
all eight pairs. The first token matched in every pair.

| Cold input | Trepannink median | vLLM median |
|---|---:|---:|
| 1,024 IDs | 4.956 s | 0.313 s |
| 2,048 IDs | 10.291 s | 0.647 s |

This is a roughly **16×** first-token gap at both lengths. The native
minimal streaming fixture and the eager vLLM service have different context
capacities, response formats, expert activation precision and tracing.
These synthetic cases establish neither general output equivalence nor
performance for arbitrary chat requests. See the [comparison protocol](release-results.md#scope-and-replay).

## Around the old boundaries

A separate one-output-ID sweep measured 12 pairs per prompt shape. Each
entry below is the difference between two medians. Distinct prefixes may route to different experts.

| Added position | Prior count | Current count | Prior prose | Current prose |
|---|---:|---:|---:|---:|
| 8 → 9 | +11.25 ms | +4.28 ms | +14.37 ms | +7.02 ms |
| 16 → 17 | +14.04 ms | +1.70 ms | +11.69 ms | −0.66 ms |

The ninth counting position went from 67.45 to 59.61 ms and the
seventeenth from 104.28 to 85.33 ms. Native was first in 22 of 24 pairs
at length six across both texts. At eight it won six of 24. The small
negative step on prose is within the variation of these measurements.

All native trace hashes agreed with the [previous sweep](results/cold-sweep.jsonl).
The [new sweep](results/attention-sweep.jsonl) retains all 288 pairs,
including 12 first-ID disagreements with vLLM on the two-ID prose prefix.
At 14 counting IDs this one-output screen gave 79.09 ms vs 56.85 ms.
Keep this separate from the main 48-output test. The output budget,
workload order and time of measurement differ.

## Where the time goes

[Device markers](results/attention-profile.jsonl) on the second Spark
give a separate diagnostic. Counting averages seven warmed decisions
with a 2,049-token capacity. For the long profile we processed one sequence
in 32-token blocks and summed the markers through positions 1,024 and
2,048. The head runs only on the counting decision. The final marker
interval in ordinary prefill measures marker overhead alone. Timings
include instrumentation overhead. They exclude host and serving time.

| Input | Experts | Attention | Remaining GPU work |
|---|---:|---:|---:|
| 14-token count | 62.6% | 27.1% | 10.3% |
| First 1,024 | 61.5% | 32.7% | 5.8% |
| All 2,048 | 59.1% | 35.3% | 5.6% |

Even eliminating the entire attention stage would leave nearly six
seconds of expert work at 2,048. The next useful experiment is a dedicated
long-prefill path that groups many more tokens per expert for matrix
multiplication. Keep the current implementation as the reference for
numerical comparisons. A new reduction order could change decisions.

## What changed

* Each CUDA block unpacks one projection weight row into shared memory.
  Its warps handle two positions each through length 16, then four each
  through length 32. Odd tails have no extra writes.
* Queries run in parallel, reading causal keys and values from staged
  rows and older positions from the live cache. We commit new rows after
  all readers of the old sliding window finish. The commit also saves
  convolution history as it was immediately before the final token.
* Large context settings split that work into smaller tiles. The 8 MiB
  scratch budget stays fixed. Longer projections use a spare MiB in the
  existing prompt allocation. The scalar and independent two-lane paths
  retain their own position and cache handling.

The synthetic CUDA test compares raw scalar attention to both packed and
raw blocks. All 264 comparisons passed for outputs, pre-final history and
complete cache, including wrap and the last legal positions at capacity
65,536. The release [whole-sequence validation](results/validation.jsonl)
still has the two known failures on prose and lookup. The new run produced
the same validation records byte for byte.

## Reproduce

The first two commands rescore public records on CPU. For the hardware
tests, build with `make -C native/decode -j4` and set `MODEL` to the release
directory. Use separate checkouts of `f70eca5` and this version for the
two native timings, copying the new `bench/prefill.py` into the earlier
checkout. The earlier build used the same script. Set the baseline port
and build as in the [matched procedure](release-results.md#scope-and-replay).

```sh
python bench/score.py bench/results/attention-pairs.jsonl
python -m bench.score_prefill bench/results/prefill-before.jsonl bench/results/prefill-after.jsonl
python -m bench.prefill "$MODEL" > prefill.jsonl
python -m bench.profile_prompt "$MODEL" > profile.jsonl
python -m bench.matched "$MODEL" paired --port "$PORT" --baseline-build "$BUILD" \
  --host "$LABEL" --revision "$REVISION" --repeats 24
python -m bench.audit_pairs "$MODEL" paired
python -m bench.cold_sweep "$MODEL" sweep --port "$PORT" --baseline-build "$BUILD" --repeats 12
python -m bench.cold_sweep "$MODEL" long --port "$PORT" --baseline-build "$BUILD" --long --repeats 4
python native/decode/attention_test.py
TREPANNINK_NUMERIC_MODEL="$MODEL" python -m unittest discover -s tests -p 'test_*prefill.py'
TREPANNINK_NUMERIC_MODEL="$MODEL" python -m unittest discover -s tests -p test_prompt_blocks.py
```
