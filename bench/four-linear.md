# Wide continuations on the GB10

**Prompt time fell by 5.0% in one four-client replay.** Total time fell
by 0.39%. That difference is too small to establish a repeatable gain
from a single pair of runs. The new flag, `--linear-continuations`,
also changed 125 of 156 sampled replies. It is off by default.

With [partial tiles](four-partial.md) enabled, this flag processes
a cached prompt's next 256 or more prefill rows using rectangular
attention products. Sliding layers gather the last 1,023 keys and
values or the entire prefix if shorter. Full layers read the cache in
place. Both reuse the [existing workspace](../native/decode/README.md).

## Fixed four-client replay

| Attention for wide continuations | Time on 73 wide continuations | All 156 prefills | Total wall time | Generated tokens/s |
|---|---:|---:|---:|---:|
| Tiled (control) | 26.64 s | 47.70 s | 435.93 s | 71.85 |
| Contiguous (opt-in) | 24.28 s | 45.32 s | 434.24 s | 72.13 |

The [measurement file](results/four-linear.json) includes both build
hashes, worker intervals by batch width, sample audits and a comparison
of matching request histories. We ran the tiled control first, followed
by the contiguous candidate on the same GB10 with Inkling 2 Mini at
depth three. Each ran the same 156 calls from 12 cases with the full
vocabulary, a 2,048-row prefill window, capacity 8,448, a 32-bit output
head and fixed prompts, seeds and response lengths. Each
replay sampled 31,322 tokens and captured all three pass endpoints and
200,058 scores per token. Replaying the draws with the full-sort sampler
also verified 25,497,987,320 bytes per run and every observation.

Prompt time sums the worker's prefill calls after four warm-ups. The
last prompt token enters decode. The control processed 50,212 prefill
rows. Of these, 33,806 came from 73 continuations with at least 256 new
rows. Total time runs from the first measured client start to the last
finish. The timings include trace writes. The regular chat service
remained loaded. We ran some low-priority build and test work during
the control. This is one pair of measurements on one machine.

To group prefill times, match the prefill slots in `rounds.json` to the
successive prefill intervals in `ticks.json`. On this fixture each
request has one such interval. The next decode on the same slot gives
the request number. Check its row count against the prompt length minus
the cached length and the final token. A cold request has zero cached
rows. A wide continuation has a cached prefix and at least 256 new rows.

The 73 wide continuations accounted for 2.36 of the 2.38 seconds
saved in prefill, an 8.9% drop for that group. The 12 cold prompts
took 3.92 and 3.94 seconds respectively. The remaining 71 short
continuations took 17.14 and 17.10 seconds.

## Where the worker spent time

Neither replay lost a decode step to a reader with two unread rows.
In both runs, 149 of the 152 rounds with prefill work processed one
prompt, two rounds processed two and one round processed three. The
longest gap between consecutive decode returns for one request fell
from 817 to 599 ms. Each gap included one prefill on another lane
(773 and 557 ms respectively). The maxima can come from different
requests and exclude time to first token.

For a separate [instrumented four-lane run](four.md), we used the
profiler's default unpacked cache and buffered writes. All four trace
hashes matched the [archived trajectories](results/four-fork-routes.json).
Over three windows of 100 four-token steps, the GPU markers spanned
46.54 ms per step on average. Experts took 26.13 ms, attention took
14.62 ms and the final stage including the output head took 3.14 ms.
The other stages took 2.66 ms together. These markers were disabled
in both timed replays.

## Cache integrity and answer changes

The tiled control reproduced all 156 output and trace hashes in the
[earlier short-list run](results/four-nucleus.jsonl). All 156 cache
boundaries agreed across the new pair. The sampler libraries were
built separately and had different file hashes. We checked that
their sources, host code (`objdump -sj .text`) and GPU disassembly
(`cuobjdump -sass`) matched.

| How the request used contiguous attention | Requests | Identical token sequences | Identical traces |
|---|---:|---:|---:|
| At least 256 new rows after a cached prefix | 73 | 7 | 0 |
| Shorter continuation reusing a prefix affected earlier | 69 | 10 | 0 |
| No affected prefix or block | 14 | 14 | 14 |

For each case we matched the exact cached tokens to an earlier
prompt checkpoint or consumed history. We marked a prefix as affected
if a wide continuation contributed to it, directly or through a
previously cached prefix. This explains why short continuations can
also change. The fixture fixes the next prompt independently of what
each run sampled.

All 156 calls opened with the same token in both runs.
For the 125 replies that diverged, the median common prefix was 14
generated tokens. At the first differing draw, 66 of 125 still had
the same highest-scoring token. The comparison stops at that draw
to keep the input history identical. These counts describe numerical
sensitivity. They say nothing about reply quality.

The [synthetic attention check](../native/decode/attention_test.py)
compares each mode with the same dense cache, inputs and positions.
All 14 direct comparisons were below the 0.01 relative L2 threshold.
The largest error was 0.00143. Keys, values, untouched slots, convolution
history and the undo record agreed byte for byte. The cases include a
double wrap, partial query stripes and a full history ending at 65,536.

On the release model, [the restore test](../tests/test_lanes.py)
compares single-sequence incremental prefill with four-lane execution
and restores from both checkpoint banks. The selected IDs and trace
bytes matched within the new mode for suffixes of 255, 256, 257 and
2,048 rows. Changing the accumulation order across modes can still
change later predictions.

## Repeating the comparison

Set `OUT` to an empty private directory with at least 50 GiB free,
`MODEL` to the release checkpoint and `FIXTURE` to the fixed Last Note
replay. The original control used the decoder from `976e835` plus the
scheduler diagnostics. The candidate used the decoder from `6e204b0`.
The commands below compare both modes on the new build. See
[four-client diagnostics](four.md) for the separate stage timing command.

```sh
make -C native/decode -j4
make -C native/sampler
python -B native/decode/attention_test.py
TREPANNINK_FOUR_MODEL="$MODEL" python -B -m unittest discover -s tests -p test_lanes.py -k linear_continuations_after_restore
python -B -m bench.last_note "$FIXTURE" "$OUT/before.jsonl" --candidate "$MODEL" \
  --compact-decode --partial-tiles --small-nucleus --direct-trace
python -B -m bench.last_note "$FIXTURE" "$OUT/after.jsonl" --candidate "$MODEL" \
  --compact-decode --partial-tiles --small-nucleus --direct-trace --linear-continuations
for arm in before after; do
  python -B -m bench.report_four "$OUT/$arm.jsonl" --fixture "$FIXTURE"
  python -B -m bench.report_four "$OUT/$arm.jsonl" --timing
done
python -B -m bench.report_four "$OUT/after.jsonl" --previous "$OUT/before.jsonl"
python -B -m bench.roof.prompt_delta "$OUT/before.jsonl" "$OUT/after.jsonl"
```
