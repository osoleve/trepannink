# How close do the experts get to the roof?

See the [next experiment](compute.md) for the block-scaled kernels, the
long-prompt crossover and the new numerical checks. The measurements on
this page describe the earlier BF16 activation path at `5299e43`.

One DGX Spark · Inkling 2 Mini release · Three passes · One request

**Single-token expert projections reached 234.0 GB/s at the median.**
Read misses alone accounted for 227.3 GB/s, about 96% of the 236 GB/s
streaming read rate we measured on the same Spark. The rest was writes.
The plotted point uses five pairs of longer windows. Pooling all the
observed bytes and time gave 228.4 GB/s.

On the 14-token prompt the expert projections moved **185 GB/s**, about
**78% of the same read rate**. The four MXFP8 layers
came closest. Their down projections reached **213 GB/s**, or 90% of that
reference. Most of the model uses NVFP4.

At 2,048 tokens, going faster took a different approach. We got
**44.7 useful TFLOP/s** out of the projections, up from 30.7. They took
**280 ms** across 48 layer visits, down from 408 ms. The whole prompt
went from 978 to **848 ms**. These are separate measurements. The isolated
kernel times below come from replaying projections in place.

![Measured GB10 roofline, with before and after projection times](results/roofline.png)

## Reading the plot

Each dot includes both matrix products for every routed expert. Moving
right means the GPU did more useful math for each byte of traffic.
Moving up means it did more useful math per second. At 14 tokens,
performance mainly depends on how quickly we can read and unpack weights.
At 2,048 tokens the same weights serve many more rows. The dot is just
past the bend in the line. Even perfect streaming would leave us with
unpacking, moving activations, partially filled tiles and issuing matrix
instructions.

The reference lines come from [this machine](results/roof-after.json).
We measured 236.0 GB/s for reads, 220.4 GB/s for copies counting both
directions, and 94.5 TFLOP/s on a dense 4,096² BF16 cuBLAS multiplication
with FP32 accumulation. The read slope meets that dense rate at about
401 FLOPs/byte. The dense rate is an optimistic reference for this mix
of kernels. Short prompts also run scalar products.

**Traffic means 32 bytes per L2 read miss or write sector.** These are
GPU-wide CUPTI counters. A write at L2 needn't reach physical memory
in the same interval. The counters cannot tell us total DRAM traffic,
CPU activity or link utilization. The percentages compare combined
GPU traffic to a measured streaming baseline. We follow the accounting
in [Panigrahy et al.](https://arxiv.org/abs/2611.29915).

| Input | Before → after, ms | Read misses, GB | Writes, GB | GB/s | FLOPs/byte | Useful TFLOP/s |
|---:|---:|---:|---:|---:|---:|---:|
| Decode | 8.59 → 8.10 | 1.841 | 0.054 | 234.0 | 3.2 | 0.75 |
| 14 | 37.6 → 34.0 | 5.89 | 0.41 | 185.1 | 13.6 | 2.52 |
| 1,024 | 256.1 → 185.6 | 18.04 | 4.16 | 119.6 | 282.0 | 33.74 |
| 2,048 | 407.7 → 280.0 | 21.47 | 8.42 | 106.7 | 419.0 | 44.73 |

## What about the next token?

Single-token decode has just **3.2 useful FLOPs per byte** in these
projections. Each visit selects eight experts. One NVFP4 down projection
only needs about 12 MB of packed weights and scales, well inside the
24 MiB cache. To keep it from becoming a cache benchmark, we saved the
operands from all 48 visits and replayed them in order, once through
gate/up and once through down. The two graphs are timed separately.
Each uses the original input for its visit. We reapply the activation
between them and check all 48 recombined outputs byte for byte.

The input was ID 11 after the 14-token counting prompt. The first
experiment targeted 65 ms per graph. Across five pairs of windows,
the median rose from [196.8 GB/s](results/roof-decode-before.json)
to [222.6 GB/s](results/roof-decode-after.json). That last figure
includes 1.842 GB of read misses and 0.054 GB of writes in 8.51 ms.
Read misses alone account for about 216 GB/s. The five new rates were
231, 234, 223, 200 and 169 GB/s. That spread prompted a longer check.

We reversed the build order and targeted 500 ms per graph. This time
the [previous build](results/roof-extended-before.json) reached
220.6 GB/s and the [new build](results/roof-extended-after.json)
reached **234.0 GB/s**. The five new rates were 211, 234, 237, 237
and 226 GB/s. The chart uses the pair with the median combined rate
for each build. The median pair on the new build took 8.10 ms per
token's worth of projections, down 5.7%. Both builds reproduced the
same probe ID and payload hash in both experiments.

Each build spent 4.86 seconds inside the ten extended timing regions.
Dividing all measured bytes by all measured time gave 216.1 versus
228.4 GB/s. This weights the two products by time sampled, whereas
the chart weights them by their contribution to a single token.
Slightly exceeding the streaming reference in individual trials is
possible because the workloads differ and that reference is a median.
These observations describe one input and machine. They don't establish
a sustained rate over a whole conversation.

## Which changes helped?

We used recorded routes and synthetic operands to screen schedules on
a second Spark. The tables and plot use release weights and inputs from
actual forward passes on the first Spark. We kept the router, the
eight-expert selection, the branch between scalar and tensor math and
the accumulation order fixed.

| Build | 14 projection ms | 1,024 projection ms | 2,048 projection ms | pp1024 | pp2048 |
|---|---:|---:|---:|---:|---:|
| [Previous](results/roof-before.json) · [prompt](results/tuned-pp.jsonl) | 37.6 | 256.1 | 407.7 | 512 ms | 978 ms |
| [Sweep](results/roof-sweep.json) · [prompt](results/roof-sweep-pp.jsonl) | 37.8 | 214.9 | 358.3 | 465 ms | 926 ms |
| [Plus unpack](results/roof-four.json) · [prompt](results/roof-four-pp.jsonl) | 33.9 | 194.6 | 305.6 | 447 ms | 869 ms |
| [Plus eight warps](results/roof-after.json) · [prompt](results/roof-pp.jsonl) | 34.0 | 185.6 | 280.0 | 441 ms | 848 ms |

* **Change the order of blocks.** For a fixed group of output columns,
  visit up to 64 neighboring tiles. Adjacent tiles of a busy expert use
  the same packed weights. At 2,048 tokens this cut gate/up read traffic
  in the NVFP4 layers from 12.95 to 10.82 GB. Extending the sweep across
  every tile slowed the screening replay.
* **Unpack E2M1 in registers.** All eight magnitudes have a zero low
  byte as IEEE half values. Two small constants hold the high bytes.
  Byte permutations select four values at a time and restore the sign,
  including negative zero. This saves conversion instructions without
  expanding the checkpoint in memory. Both scalar and tensor kernels use it.
* **Give a wide block eight warps.** Each block now covers 128 output
  columns. The 14-ID path keeps its four-warp blocks. The small difference
  on that prompt is repeat variation.

The last step is a useful warning about optimizing for GB/s in isolation.
At 2,048 tokens, read traffic went up slightly while projection time fell
another 26 ms. The goal is to finish the right work sooner.

Prompt timings are medians from [bench.prefill](prefill.py) with resident
weights, a fresh sequence, tensor prefill, and no head inside the timing
window. The earlier run had five timed repeats. Each new build had nine,
alternating lengths after one warm-up apiece. The final pp2048 trials
ranged from 844 to 1,375 ms. We kept the slow first trial. The untimed
next-token probe reproduced the original tensor build's ID and trace
hash at both lengths. These are serial runs on a shared machine with
unlocked clocks.

## How much survives a real request?

Both servers were resident on the same Spark. Requests ran serially,
alternating order with a warm-up for each service. The timer starts
before the loopback HTTP connection and ends at the first parsed ID.
Cold means zero cached inputs. Both stacks used the same release weights
and greedy decoding. Trepannink used BF16 expert activations, tensor prefill
and an FP32 head. vLLM used quantized expert activations.

| Fixture | Trepannink | vLLM | Trepannink first |
|---|---:|---:|---:|
| Count, 14 cold → 48 | 61.63 ms | 66.04 ms | 17/24 |
| Lookup, 128 cached + 6 new → 31 | 50.39 ms | 64.71 ms | 24/24 |
| 1,024 cold → 1 | 539 ms | 312 ms | 0/6 |
| 2,048 cold → 1 | 955 ms | 697 ms | 0/6 |

On [count](results/roof-pairs.jsonl) the median paired saving was
4.95 ms. Combining consecutive opposite-order pairs gave a one-sided
95% lower bound of 1.022 for the median vLLM/native time ratio. **Order
mattered.** Trepannink won all 12 when it started the pair, leading by
11.94 ms at the paired median. It won 5 of 12 when vLLM started, trailing
by 1.02 ms at the paired median. These comparisons are specific to
the 48-ID continuation and the request schedule.

In a [follow-up with 250 ms idle](results/roof-spaced.jsonl) before
every counting request, Trepannink won **21/24**. The medians were
**61.77 vs 68.87 ms**. Trepannink won 12/12 when it went first and
9/12 when vLLM went first. The median paired saving was 6.34 ms and the
order-balanced lower bound was 1.036. The [second trace audit](results/roof-spaced-audit.json)
matched the first. The follow-up was prompted by the order effect.
The two runs were sequential, so we can't attribute the change to the
pause alone.

The [long prompts](results/roof-long.jsonl) still favored vLLM in all
12 pairs. Both services returned the same first ID throughout. Native
first-ID latency came down from 614 and 1,076 ms in the previous runs.
The HTTP path includes prefix preparation and first prediction, which
are outside the prompt-only timing window.

Through the full request and trace drain the rates were 42.71 vs 36.59
output IDs/s on count and 41.86 vs 36.03 on lookup, Trepannink first.
The [audit](results/roof-audit.json) reopened 1,543,457,760 bytes from
1,896 timed native predictions. Each prediction includes all three loop
endpoints, the full FP32 score vector and the generated ID. The two
trace hashes match the [previous audit](results/tuned-audit.json).
This is the standard observation stream. Layer debugging and CUPTI
were off during HTTP measurements.

## Did the math change?

The GPU [unpack check](roof/check_unpack.cu) compared every one of the
4,294,967,296 possible packed 32-bit words against CUDA's E2M1 conversion,
including both signed zeros. All matched. A targeted Compute Sanitizer
memcheck with both formats, 64 rows and a partial final sweep reported
zero errors.

In [default mode](results/roof-exact.jsonl), all 220 predictions matched
the original `8bd9b25` reference byte for byte on direct and incremental
prediction and after restoring a last-token fork. This includes all three
loop endpoints and all 200,058 FP32 scores for each prediction.

All 20 [tensor-mode records](results/roof-drift.jsonl) match the
[previous tensor run](results/tuned-drift.jsonl), excluding build metadata.
Each fixture covers one prompt decision and ten forced inputs. The trace
hashes include the complete score vectors. The same five incremental
top-ID differences from the original scalar reference remain across 220
decisions. Tensor mode stays opt-in. See the [drift analysis](tensor-tuning.md)
for why a small number of changed IDs can still matter for experiments.

## What was actually measured?

The diagnostic build runs a normal forward pass with graph capture off.
At each visit it replays gate/up on the actual routed inputs, runs
the activation, then replays down. It recombines the experts and checks
all output bytes against that visit's original result. Routing, activation,
combination, attention and observation are outside the projection timer.
The hot and rotating controls are separate from these totals.

* Each prefill event interval covers a repeated graph, targeting about 65 ms.
  Divide time and bytes by repetitions **before** summing across visits.
  Each visit contributes once per projection. These are repeated samples
  of one set of routes. They cannot establish performance on other prompts.
* Useful work is `2 × 2304 × (2304 + 1152) × 8 × tokens × 48` FLOPs.
  The plotted rate excludes padded rows. Issued rows exceeded useful rows
  by 24.6%, 10.1% and 5.5% for the three prompt lengths. Scalar groups count actual rows.
* CUPTI PM sampling requests 1 ms intervals. We sum
  `lts__t_sectors_op_read_lookup_miss_realtime.sum` and
  `lts__t_sectors_op_write_realtime.sum` in one pass. The sampler runs
  in its own process. Each timed region has 10 ms idle margins. The
  reducer uses bins starting within a 3 ms extension at either edge
  and checks continuous coverage, bin widths and host vs event duration.
  It doesn't subtract background activity. Published records contain
  the integrated bytes and bin counts for each region.
* The calibration streams 512 MiB against 24 MiB of L2. Five unprofiled
  trials set each reference. With counters active, median read and copy
  throughput were 233.7 and 222.7 GB/s. The five copy trials registered
  512.12–512.31 MiB read and 511.98–512.64 MiB written per copy.
  The read kernel also stores a small checksum.
* The locality control reuses the same 512 activation slots. Repeating
  one expert produced just 12–13 kB of gate/up read misses per invocation.
  Rotating through 64 experts produced 3.00 MB. For down the same comparison
  was 6 kB versus 1.50 MB. Repetition can make an isolated expert look
  almost free to read. Even real routed batches may retain some data
  between repeats, especially on short prompts.

## Reproducing the measurements

Use a quiet GB10, CUDA 13 with CUPTI and its PM sampling example headers,
and the Python environment from the [release checks](tensor-prefill.md#reproducing-it).
Set `MODEL` to an absolute path. The diagnostic library and local package
copy live under the ignored build directory. The serving library keeps its
normal entry points.

```sh
make -C bench/roof -j4 all build/check_unpack
bench/roof/build/check_unpack
cd bench/roof/build
PYTHONPATH=../../.. python -m bench.roof.run "$MODEL" routed
PYTHONPATH=../../.. python -m bench.roof.run "$MODEL" single --decode-only
PYTHONPATH=../../.. python -m bench.roof.run "$MODEL" extended --decode-only 500
cd ../../..
python -m bench.roof.report bench/roof/build/routed --save routed.json
python -m bench.roof.report bench/roof/build/single --save single.json
python -m bench.roof.report bench/roof/build/extended --save extended.json
python -m bench.roof.plot bench/results/roof-before.json routed.json roofline.png \
    --decode bench/results/roof-extended-before.json extended.json
python -m bench.prefill "$MODEL" --window 2048 --mma-attention --repeats 9
```

The sampler needs GPU counter access. On an admin-only host, an authorized
operator can review and build the small [counter reader](roof/counters.cpp)
and add `--sudo-counters` to the run commands. That uses `sudo -n`
for the reader alone. No driver configuration change is required. Leave the
model runner unprivileged. Use fresh output directories for each run.

For the baseline, copy `bench/roof` without its build directory into
a separate checkout of `015644c` and run `make -C bench/roof -j4 all
CPPFLAGS=-DROOF_LEGACY_GRID`. Skip the unpack check on that checkout.
The report uses the standard library. Only the plot needs Matplotlib.

The [previous study](tensor-tuning.md) describes the HTTP fixtures and
the exact versus tensor comparisons. To repeat the HTTP timing, supply
the same local server port, release revision, exact serving build ID
and anonymous machine label as in the [paired plan](results/roof-pairs.jsonl).
Each output directory must be new. The first run used the harness from
`015644c`. The follow-up added the optional spacing flag.

```sh
python -m bench.matched "$MODEL" pairs --port "$PORT" --revision "$REV" \
    --baseline-build "$BUILD" --host "$LABEL" --tensor-prefill --repeats 24
python -m bench.audit_pairs "$MODEL" pairs
python -m bench.score pairs/pairs.jsonl
python -m bench.cold_sweep "$MODEL" long --port "$PORT" --baseline-build "$BUILD" \
    --tensor-prefill --long --repeats 6
python -m bench.score_sweep long/sweep.jsonl
```

For the spacing check repeat the first command with `--spaced-count`
and a different output directory. Audit that directory too. It contains
only one fixture, so it is ineligible for the two-workload speed screen.
