# Should three query heads share their value reads?

**Keep the existing kernel.** On an NVIDIA GB10, each of three query
heads can read the same 128 BF16 values for itself and still finish
sooner than our fastest attempt at sharing the load. All five attempts
preserved every captured byte. The faster-looking schedule on paper
lost 11 of 12 pairs at each length.

![Time saved per four-token step at short and long histories](results/four-values.svg)

The dashed line comes from the [previous fixed replay](four-partial.md).
Trepannink took 441.05 s with all observations. A historical vLLM
run took 436.46 s without them. Spread over the 6,894 four-token
steps with everything else held fixed, that gap is **0.666 ms per
step**. The separate 43.75 ms decoder target requires saving 3.52 ms.

## Where the time went

Each step predicts one token for each of four requests. At each of
48 attention visits, three query heads use different probabilities
with the same value rows. We already share the corresponding key reads.
Woz suggested measuring the value stage in isolation before changing it.

We tried two ways to keep the original arithmetic. The first loads a
four-channel packet per thread and updates all three query heads.
The second works on a single channel per thread. It keeps eight sums
per query in registers or splits them across two or four cooperating
groups of threads. Every variant adds the same rows to the same eight
sums, then combines them in the original order.

| Value stage across 48 visits | Short | Long |
|---|---:|---:|
| Existing per-query kernel | 1.096 ms | 2.833 ms |
| Same kernel under another label | 1.081 ms | 2.868 ms |
| Three heads, unroll by two | 1.726 ms | 3.181 ms |
| Three heads, unroll by four | 1.487 ms | 3.080 ms |
| Eight sums in one thread per channel | 7.782 ms | 8.609 ms |
| Two stripes | 5.726 ms | 6.519 ms |
| Four stripes | 3.016 ms | 4.212 ms |

These are medians from the [initial screen](results/four-values-screen.jsonl).
Each alternative ran twice at each length, reversing the order against
a fresh control. We discarded five warm steps and measured 20.
Three GPU timestamps per visit bracket the value kernel and an adjacent
empty interval. We subtracted the latter as an estimate of marker cost.
The compiler reported zero register spills. Sharing a load in source
code still changes parallelism, register usage and the final reduction.
We didn't measure DRAM traffic here, so the timings can't tell us how
many redundant reads hit in cache.

## A second test without timing kernels

Kit suggested running the reference against itself and balancing the
order. Each comparison got 12 matched pairs, six in either order.
The order of the three comparisons rotated. The two candidates were
the fastest packet and fastest striped versions from the screen.
The paired unit is a **whole window** of 36 steps after five warm
steps. The lane clock includes the forward pass, transfer and
verification. The wall clock adds sampling and the readers, including
draining the final output and closing the files.

| Time saved, median per step | Short, lane | Long, lane | Short, wall | Long, wall |
|---|---:|---:|---:|---:|
| Same kernel | −0.07 ms | +0.09 ms | −0.10 ms | +0.12 ms |
| Three heads | −0.39 ms | −0.34 ms | −0.39 ms | −0.32 ms |
| Four stripes | −1.95 ms | −1.36 ms | −1.95 ms | −1.34 ms |

The fastest alternative lost time in both orders. On long histories,
when the reference went first the median loss was 0.24 ms, and
when the candidate went first it was 0.38 ms. Dot's chart shows
the individual pairs with the third and tenth ordered differences
as endpoints. For independent continuous draws with a common median
this sign interval has 96.14% coverage. We repeated the same
histories on one machine. The bars describe timing repeatability
and don't quantify uncertainty across prompts.

Each length uses four release prompts from The Last Note. The short
ones start at 533–546 tokens. For the long ones we prefilled
4,426–4,668 tokens and, in the second test, sampled another 192
before saving the common state. The median control in that test took
42.16 ms short and 48.11 ms long. Repeating the same history isolates
the kernel. It doesn't reproduce the HTTP scheduler or the workload
mix. As Ellis pointed out, the [fixed-run counts](results/four-bounded-context.json)
are very uneven. Only 136 steps belonged to the shortest bin and
1,476 to the 4,097–5,120 bin. Most steps fell in between.

For every arm we restored each lane's cache and RNG, recaptured the
graph and verified the on-disk SHA-256 against the reader's receipt.
The hashes cover all three loop endpoints, 200,058 FP32 scores and
the sampled ID at every step, including warm-up. All four hashes
matched the reference for the corresponding window in all 48 screen
and 144 follow-up trials. The [paired records](results/four-values-pairs.jsonl)
contain timings and receipts without prompt text or scores.

Nell's [1 Hz health check](results/four-values-health.json) recorded a
median SM clock of 2,411 MHz in both groups, a peak of 80 °C, no
sampled thermal or power-cap flags, and no swap-outs. There were
1,194 system-wide page swap-ins and nine microseconds of full
memory pressure across those two intervals. Background work included
low-priority compilation during the long group. The memory clock was
unavailable. The readers wait on the previous four writes before
queueing the next four. We didn't record per-write queue times.

## Reproduction

Check the receipts, pair order, measurements and figure locally with
`python -m bench.roof.value_report --plot bench/results/four-values.svg`.
For the device run, use the same private fixture, model and environment
as the [fixed replay](four-partial.md#reproducing-the-measurements).
The probe builds a separate decoder and runs in a fresh process.
Use a private directory on a filesystem supporting direct writes.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
make -C native/sampler
make -C native/decode -j4
python -m bench.roof.build_values
export PYTHONPATH="$PWD/bench/roof/build/values:$PWD"
python bench/roof/four_values.py "$MODEL" "$FIXTURE" "$WORK/screen.jsonl" \
  --profile --steps 20 --pairs 2 --lengths long short
python bench/roof/watch_run.py "$WORK/private-hz.jsonl" -- \
  python bench/roof/four_values.py "$MODEL" "$FIXTURE" "$WORK/pairs.jsonl" \
  --steps 36 --pairs 12 --variants alias unroll four --lengths long short --advance-long 192
python bench/roof/watch_run.py --summary "$WORK/pairs.jsonl" "$WORK/private-hz.jsonl"
```

Only the benchmark copy contains the [experimental kernels](roof/four_values.cuh).
Revisit sharing if a different layout can reduce actual traffic without
losing parallel work. The next opportunity we measured was in sampling.
