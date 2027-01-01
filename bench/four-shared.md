# Sharing controller weights in four-lane decode

**Sharing both controller projections saved about 0.22 ms per four-token
step** in the two stages that run them. The change helped in all 12
paired windows of the first experiment and all eight of a second one.
The production decoder also computes one input for the query, key and
value projections on sliding layers without active controllers. It
retains the existing router and a separate normalization kernel.

## Fixed replay with full capture

| Build | Full-width decode steps | Mean time per four-token step | Prompt time, 156 calls | Wall time | Generated tokens/s |
|---|---:|---:|---:|---:|---:|
| Control | 6,894 | 46.94 ms | 47.35 s | 437.22 s | 71.64 |
| Shared controllers and ungated inputs | 6,898 | 46.84 ms | 47.07 s | 436.20 s | 71.81 |

All 156 calls had the same cached prefix lengths, sampled tokens and
trace hashes. We matched requests by case and turn and compared all
25,497,987,320 bytes of records directly. Each build also passed a
full-sort replay of all 31,322 sampled decisions. The control reproduced
the [archived run](results/four-nucleus.jsonl). The candidate saved
1.02 seconds overall (0.23%). Lane widths varied slightly with scheduling.
Mean step time measures the worker call through trace verification for
steps with four active lanes, before sampling and with stage markers off.

Both builds used the same Inkling 2 Mini release checkpoint, full
200,058-token vocabulary, three passes through the middle layers, FP32
output head, row-major NVFP4 experts, 2,048-token prefill window, capacity
8,448 and both prefix checkpoint banks. Four clients replayed the same
12 cases with fixed prompts, seeds and generation lengths. The final
prompt token entered decode. Both runs used compact decode, partial
tiles, the same short-list sampler binary and direct trace writes.
[Linear continuations](four-linear.md) stayed off.

We ran `7213ab6` first, then the candidate on the same GB10 with CUDA
13.0.88. Each run had four warm-up requests. Timing includes capture
and runs from first measured client start to last finish. The existing
service remained loaded. Low-priority compilation overlapped part of
the control. This single pair cannot establish a repeatable throughput
difference. See [the measured totals](results/four-shared.json).

## Isolating each change

The separate [stage measurements](results/four-shared-stages.jsonl)
use the [four-lane diagnostic](four.md) with the same model, cache and
sampling settings. They start from the four prompts in
[`bench.four_routes`](four_routes.py). Before each variant we restored
the same prefix and random state for each active slot, invalidated the
graph for that slot mask and recaptured it. Variants ran in balanced
order across windows. The first four steps of each window were excluded
from timing. We checked all steps, including warm-ups, for identical
sampled IDs and trace bytes using separate SHA-256 digests. All variants
agreed within every window.

Each difference below is the median of paired changes in mean time per
decode step, in microseconds. Negative values mean less time. A step
produces one token per active slot. The controller measurements sum all
48 visits of the stages before attention and before the experts. The
input measurements sum the stage before attention and attention itself.
The router measurements cover the whole expert stage.

### Controllers and sliding inputs

The first comparison used 12 windows of 12 timed steps each. The second
used eight windows of 16 timed steps each. All four lanes were active.

| Change | Comparison | Measured stages | Change (µs/step) | Faster windows |
|---|---|---|---:|---:|
| Four-row down projection | Original | Controller stages | −40.6 | 10/12 |
| Four-row up projection, one warp per token | Original | Controller stages | −10.8 | 10/12 |
| Down plus up, one warp per output channel | Original | Controller stages | −218.5 | 12/12 |
| Fuse up projection with normalization | Same shared down, separate scalar up | Controller stages | +10,344.8 | 0/12 |
| Up projection alone, one warp per output channel | Original, second run | Controller stages | −189.1 | 8/8 |
| Add shared down projection | Shared up alone, second run | Controller stages | −41.6 | 7/8 |
| Both shared projections | Original, second run | Controller stages | −222.4 | 8/8 |
| Reuse the input on ungated visits | Both shared projections | Input and attention | −37.9 | 6/8 |
| Also copy the shared input to each controller | Both shared projections | Input and attention | −67.2 | 5/8 |
| Also share a read-only input across controllers | Both shared projections | Input and attention | +0.4 | 4/8 |
| Both shared projections and ungated input reuse | Original, second run | All GPU stages | −213.9 | 6/8 |

The [down projection](../native/decode/residual.cu) keeps one block per
rank. The up projection lets each warp load one channel's weights once
and maintain independent accumulators for four rows. It preserves the
scalar reduction order and rounding. The fused trial reduced each
branch and token in one block to preserve the normalization order.
That left too little parallel work.

On 20 of 48 visits the sliding layers have one residual query, one
normalization and no active controller. On those visits the lane decoder
passes one buffer to all three projections. Later passes still apply
three different controllers. Copying a shared input into their work
buffers was inconsistent, with a **+29.8 µs** mean change despite the
negative median. Keeping the three outputs separate avoids a dependency
between their in-place updates.

### Router

We tried the existing `route_rows` kernel with two through four active
rows. Eight experts per block leaves only 16 blocks for 128 experts.
For the most promising smaller tile, one expert per block, we ran an
additional paired comparison with the selected controller and input
changes enabled in both versions.

| Active lanes | Eight experts per block vs original, expert stage (µs/step) | Faster windows | One expert per block vs original router, expert stage (µs/step) | Faster windows | One expert per block, all GPU stages (µs/step) |
|---:|---:|---:|---:|---:|---:|
| 2 | +117.8 | 0/6 | −54.5 | 7/12 | +14.7 |
| 3 | +1.2 | 3/6 | +4.6 | 6/12 | +24.6 |
| 4 | +184.8 | 0/12 | −43.7 | 9/16 | +44.9 |

The [isolated router check](roof/check_router.cu) compared all 128
scores on every active row across 48 visits and checked untouched
storage. All four tile sizes matched. With warm synthetic weights,
one expert per block took 135.2 µs for 48 four-lane launches against
192.7 µs for the original router. These are medians of 20 groups of
32 graph replays per variant. The full-model comparison did not show
a consistent payoff, so decode keeps the original router.

## Repeating the checks

Use absolute paths for the release model in `MODEL`, the fixed replay
in `FIXTURE` and the private capture directories. Set `OUT` to an empty
directory and `CONTROL` to the directory with the earlier replay. Run
the same replay and audit on the control checkout with the same sampler
first. Keep both sets of captures until comparison.

```sh
make -C native/decode -j4
make -C native/sampler
make -C bench/roof build/check_router
bench/roof/build/check_router > "$OUT/router.txt"
(
  cd native/decode
  /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_121 residual_test.cu residual.o -o "$OUT/residual"
  /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_121 moe_test.cpp moe.o -o "$OUT/moe"
)
"$OUT/residual"
"$OUT/moe"
python -B -m bench.last_note "$FIXTURE" "$OUT/run.jsonl" --candidate "$MODEL" \
  --compact-decode --partial-tiles --small-nucleus --direct-trace
python -B -m bench.report_four "$OUT/run.jsonl" --fixture "$FIXTURE"
python -B -m bench.report_four "$OUT/run.jsonl" --timing
python -B -m bench.report_four "$OUT/run.jsonl" --previous "$CONTROL/run.jsonl"
```

The synthetic expert test now queues input uploads on its nonblocking
compute stream. We observed an intermittent mismatch on both builds
with the previous test. In a stress check with the same expert object,
the original transfer order produced one mismatch in 1,296 grouped
comparisons. The ordered version passed all 1,296. This change is
confined to the test.
