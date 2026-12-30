# How far did the Spark get?

Inkling 2 Mini release · Three passes · One DGX Spark · One request at a time

**Trepannink processed 2,048 tokens in 978 ms at the median.**
That's 10.6× the prompt throughput of [the original build](attention-tiles.md).
This measurement stops after normalization. vLLM still led on long
HTTP requests. On the 14-token cold prompt, [the number of output IDs
requested](#what-if-we-ask-for-just-one-output-id) changed the race.

## Prompt processing alone

Same synthetic IDs, sequence reset, one warm-up per length, five alternating
measurements and one untimed probe after each. Times are medians across
separate runs on the same host. Within each build and mode the probe ID
and full payload hash repeated. Each probe chose ID 220.

| Build | pp1024 | pp2048 |
|---|---:|---:|
| [Original](results/prefill-after.jsonl) | 4,963 ms | 10,371 ms |
| [First tensor build](results/tensor-pp.jsonl) | 573 ms | 1,103 ms |
| [Tuned default](results/tuned-default.jsonl) | 4,572 ms | 9,587 ms |
| [Tuned tensor](results/tuned-pp.jsonl) | **512 ms** | **978 ms** |

The tuned default path improved throughput by 8.6% at 1,024 and 8.2% at
2,048 over the original, preserving both complete probe hashes.
The tuned tensor medians work out to 2,002 and 2,094 input IDs/s.
The pp2048 trials ranged from 972 to 1,245 ms. The extra first run
to warm the graph is excluded. A few hundredths of a second on one
run can easily be clock variation.

### What we changed

The [first experiment](tensor-prefill.md) measured how much expert overlap
survives each loop and separated expert grouping from tensor attention.
For the second round we kept the same router and changed three pieces.

* Each warp can now read 32 adjacent value channels and reuse the same
  query probabilities for four sets of eight output channels. This works
  for full and sliding attention. The smallest projections share the input
  over eight warps.
* The 64-row expert projection and its short tails share one compiled
  kernel. Limiting register use lets the Spark schedule more blocks
  concurrently. More aggressive limits slowed the synthetic replay.
* Partial controller tiles read the final live row for unused lanes and
  suppress their writes. A 14-token request can use the tiled controller
  without advancing the sequence to 16.

We screened launch choices with synthetic data, including a replay of the
release model's router assignments. Only full-checkpoint timings appear in
the tables. The two rounds used different builds. Their end-to-end difference
can't be attributed to any one kernel.

## First generated token over HTTP

Cold means zero cached input IDs, with both servers and graph shapes
already warm. On each serialized pair the client starts its clock before
opening the connection and stops when it parses the first generated ID,
which can precede visible text. The services alternate which one goes
first. The short cases check every generated ID. For long prompts we
request one ID. All requests used the same release weights and greedy
decoding. Trepannink used BF16 expert activations and an FP32 head. vLLM
used quantized expert activations.

| Prompt | Pairs | Native median | vLLM median | Native first |
|---|---:|---:|---:|---:|
| Count, 14 cold IDs | 24 | 64.91 ms | 64.84 ms | 12 |
| Lookup, 128 cached + 6 new | 24 | 52.54 ms | 64.43 ms | 24 |
| pp1024, cold | 6 | 614 ms | 310 ms | 0 |
| pp2048, cold | 6 | 1,076 ms | 666 ms | 0 |

**Count is a tie in practice.** The median paired saving was 0.28 ms.
When Trepannink went first, it led by 0.77 ms. When it went second, it
trailed by 0.79 ms. The lower one-sided 95% bound on the median
order-balanced first-token speed ratio was 0.970. At that sample size,
neither 12 wins nor the small difference between medians supports claiming
a reliable lead.

Through the complete request and trace drain, the [matched runs](results/tuned-pairs.jsonl)
produced 41.46 vs 36.43 generated IDs/s on count and 40.66 vs 35.88 on
lookup, native first. The [audit](results/tuned-audit.json) verified all
1,896 timed native predictions and 1,543,457,760 bytes. That includes the
three loop endpoints, full FP32 scores and token ID for each generated
prediction. The native reader reduces and writes each record before token
delivery. Per-layer debug dumps are separate. Only Trepannink incurs this
observation cost.

The [long pairs](results/tuned-long.jsonl) include native prefix setup at
the last 64-ID boundary before prediction. Both services selected the same
first ID in all twelve long pairs. The fixture is a local ID
stream with direct prediction after any explicit cache restore. Chat
through Hermes uses an incremental path and has different overhead.

### What if we ask for just one output ID?

The [length sweep](results/tuned-short.jsonl) requested one ID on 24
prefixes of count and prose with six pairs apiece. At 1, 2, 4 and 6
input IDs, Trepannink had a lower median on both sources. At 8 IDs the
winner depended on the source. vLLM had a lower median on every tested
prefix of 9 IDs or longer. The two-ID prose prefix produced different
tokens in all six pairs. These remain in the timing file.

The 14-ID count input has the same hash in both tests. With a single
output requested the medians were 65.05 ms vs 56.30 ms and vLLM won
all six pairs. The matched run requested 48 outputs. The tests ran at
different times and had different surrounding requests.

We followed up with a [controlled comparison](results/tuned-budget.jsonl).
We held the 14 input IDs fixed and varied only the engine and requested
output count, with a fresh cache salt each time. We ran all 24 permutations
of the four requests, one permutation per round in a seeded random order.
Each request occupied each position six times. This balances order within
rounds. Timing can still depend on clock state and the previous round.

| Requested IDs | Trepannink median | vLLM median | Native first | Median paired saving |
|---|---:|---:|---:|---:|
| 1 | 64.00 ms | 57.91 ms | 1/24 | −5.99 ms |
| 48 | 64.52 ms | 68.70 ms | 16/24 | +5.08 ms |

Comparing **48 vs 1 within each round**, requesting 48 added a median
**9.56 ms** to vLLM's time to first ID. It increased that time in 24 of
24 rounds. The corresponding Trepannink increase was **0.45 ms** in the
median and positive in 18 of 24 rounds. These are medians of paired
differences, so they can differ from subtracting the two column medians.

That result explains why a single-ID test can tell a different story on
this stack. It doesn't isolate where the extra time is spent. The
48-ID race also varied between runs. We wouldn't claim a consistent
native lead on this cold prompt. The [capture audit](results/tuned-budget-audit.json)
checked all 1,176 timed native predictions and found an identical first
record across budgets, including all scores and loop states.

## Should I turn this on for a research run?

**Keep the default for an experiment that needs the same latent trajectory.**
For throughput experiments use `--tensor-prefill` on one lane. Choose one
mode before collecting data. Keep the serving path and prefix boundaries
fixed between arms, including when replaying the same text. The CLI records
this option in both the receipt and the archived decision rows.

The [forced-input comparison](results/tuned-drift.jsonl) uses the same
20 prompts as the [first test](tensor-prefill.md), each followed by ten
fixed input IDs. No generated choice can change the next input. The
reference is the original `8bd9b25` build. No first ID changed. Later
choices and intermediate states did change.

| Comparison | Changed top IDs / 220 | Mean total variation | Worst total variation |
|---|---:|---:|---:|
| Direct tensor vs original | 5 | 0.0311 | 0.1400 |
| Incremental tensor vs original | 5 | 0.0311 | 0.1400 |
| Direct tensor vs incremental tensor | 2 | 0.0162 | 0.0732 |
| Replayed vs fresh incremental tensor | 0 | 0 | 0 |

The two sets of five differ. The incremental run changed a choice on
the 511-ID input, the direct run on the 1,023-ID input. On the latter
input the largest relative L2 change in the third pass was **21.5%**
for direct prediction. A few changed argmaxes can coexist with substantial
movement in the state we want to measure. Neither branch is a ground
truth for model quality. These related inputs are a sensitivity test.

The [tuned default run](results/tuned-exact.jsonl) matched the original
on **all 220 records, byte for byte**, in direct and incremental modes and
after a last-token edit and restore. This covers all three loop endpoints
and the complete score vector. The tuned default uses the same math as the
original on these inputs.

We also [tested interrupted streams](../tests/test_tensor_prefill.py) on
the release checkpoint at 25 lengths up to 2,080. Each run closed after
the first prediction with queued work outstanding, restored the saved
prefix and changed the final prompt ID. Each restored sequence matched a
fresh incremental run byte for byte. The direct path also reproduced its
own outputs on graph replay. This checks the last-token fork operation.
It does not imply invariance under arbitrary splits of a conversation.

Standalone tests checked attention with synthetic weights and both cache
layouts, short and wide expert routing in NVFP4 and MXFP8, and partial
residual blocks against the serial path. Compute Sanitizer found no
errors in the targeted memory and synchronization checks. These tests
do not certify a full model against a high-precision oracle.

## How to check the results

Follow the [build and test procedure](tensor-prefill.md#reproducing-it).
To repeat the default check, use the same private reference with
`python -m bench.check_windows "$MODEL" "$OUT/reference.npz" --exact`.
To repeat the short length sweep, omit `--long` from the six-pair cold
command and choose a fresh output directory. For the controlled comparison, run
`python -m bench.first_budget "$MODEL" budgets --port 8004 --baseline-build "$BUILD"`.
It reopens and audits the binary records before printing its summary.

```sh
python -m bench.score bench/results/tuned-pairs.jsonl
python -m bench.score_sweep bench/results/tuned-long.jsonl
python -m bench.score_sweep bench/results/tuned-short.jsonl
python -m bench.score_prefill bench/results/prefill-after.jsonl bench/results/tuned-default.jsonl
```

The paired throughput screen applies only to the matched continuations.
The sweep retains first-ID disagreements. The default prefill check
requires matching probe hashes. All measurements use the release checkpoint.
