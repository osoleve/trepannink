# Overlapping host verification with four-lane decode

The full change saved **9.02 seconds (2.08%)** in one fixed replay
on a GB10. All 156 requests had identical cache boundaries, output
IDs and trace digests across the four runs. A byte comparison of the
control and final captures also matched all 25,497,987,320 bytes.

## Fixed replay

Each row adds one change to the previous row. The four clients replayed
12 cases, with 366,223 prompt tokens, 315,855 cached tokens and 31,322
sampled decisions in total per build. Each request has its own seed.
The final prompt token goes through decode. Elapsed time runs from
the first measured request through the last response and includes
capture. Four three-token warm-ups precede each run.

| Build | Steps with four active lanes | Mean ms per four-token step | Prefill (s) | Outside worker calls (s) | Elapsed (s) | Output tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| 9c6483b control | 6,898 | 46.503 | 47.31 | 5.85 | 433.76 | 72.21 |
| One host copy and one finite check | 6,893 | 46.442 | 47.26 | 4.47 | 431.80 | 72.54 |
| Also sample device logits | 6,898 | 46.324 | 47.33 | 0.96 | 427.29 | 73.30 |
| Also run one forward ahead | 6,894 | 45.944 | 47.20 | 1.13 | 424.75 | 73.74 |

Worker intervals cover prefill and the lane step through trace
verification. Host sampling falls outside those intervals. Device
sampling falls inside. When feedback is active, one forward can start
in a preceding interval. Compare whole runs or the paired windows below
to assess the time saved. Across the final run including warm-ups,
all 6,766 extra forwards committed. The fixed schedule did not
exercise cancellation. Separate tests below check recovery.

All runs used Inkling 2 Mini with three passes through the middle
layers, the full 200,058-token vocabulary and FP32 head, temperature
0.65, top-p 0.95, the [short list](four-nucleus.md), row-major NVFP4
experts, compact decode, partial tiles, a 2,048-token prefill window,
capacity 8,448, both checkpoint banks and direct trace writes. Linear
continuations stayed off. The same local service remained loaded.
The builds ran in table order. Low-priority builds overlapped parts
of the first two runs. Scheduling and device conditions vary, so the
difference in wall time is an estimate from one sequence of runs.

Each capture also passed an independent full-sort replay of the
saved scores with the original uniforms. The audit checks token IDs,
support sizes, observations and hashes. The [results](results/four-feedback.json)
include a digest of the ordered case, turn, cached length, output hash
and trace hash tuples for comparison with the [archived run](results/four-nucleus.jsonl).

## Paired four-lane measurements

The [diagnostic](roof/four_feedback.py) restores the same four
[route-study prompts](four_routes.py) for each path in a window,
changing seeds between windows. Each path runs in each order position
three times. A four-step warm-up per path precedes 12 windows of 16
four-token steps. Each interval includes dispatch, sampling, trace
verification and record construction, including the first launch and
last drain. The diagnostic keeps the records in memory and hashes them
after the clock stops. It excludes HTTP, prefill, observers and disk
writes. Each window requires identical payloads, sampled tokens, retained
counts and uniforms for all paths.

| Change relative to the preceding path | Median ms saved per four-token step | Faster windows | Range of savings (ms per step) |
|---|---:|---:|---:|
| Eliminate the extra copy and finite check | 0.134 | 8 of 12 | -0.352 to 1.139 |
| Sample the device logits | -0.002 | 6 of 12 | -0.787 to 0.433 |
| Run one forward ahead | 0.956 | 12 of 12 | 0.602 to 1.972 |
| All changes together | 1.069 | 12 of 12 | 0.721 to 2.130 |

The complete path saved a median 1.069 ms per four-token step and
won every window. Device sampling alone was essentially tied in these
windows. It finished 4.52 seconds sooner than the single-copy run on
the full workload, but these measurements do not establish a repeatable
standalone saving for that change.

Each comparison subtracts mean step times within each window before
taking the median. The last row compares the first and last paths
directly. All paths use one build. The original path uses the copying
ABI and public sampler validation, so it isolates the host work while
sharing the same compiled sampler kernels.

## Ownership, feedback and recovery

A ring slot stays borrowed until Python owns its immutable copy. Direct
sampler calls still validate their inputs. The batched device path uses
the logits already on the decoder stream. Sampling finishes before the
scheduler checks which readers have space for two replies. All traces
must pass validation before publication.

Only four continuing jobs can start an extra forward. The scheduler
checks each sampled token in the original vocabulary before launch.
A stop on any lane prevents launch unless that request ignores EOS.
The fixed replay ignores EOS, so it cannot measure this saving.
Compact score indices pass through the output map on device before
input lookup.
The next forward writes its endpoints to device memory. It publishes
a trace only when slot mask, requests, step numbers and input tokens
match the next call. That keeps the ring at four records. A cancellation
or changed batch rolls back the pending histories and overwritten
sliding KV rows, including packed key tags. Neither prefix checkpoint
is used as scratch.

The scheduler tests cover direct and mapped stops before launch,
ignored stops and a disconnect after launch. The GPU tests check the
launch counters at a chat stop with both the full and INK-8859-1 output
maps. They also cover all 15 active-slot masks, mixed greedy and sampled
draws, and committing or undoing work across the 1,024-token window
boundary.

## Reproducing the measurements

Use private paths for the release model, fixed fixture and an empty
output directory. Build and run each checkout separately. The control,
single-copy, device-sampling and feedback revisions are `9c6483b`,
`3daeb3c`, `29d2b75` and `0a046aa`. Use the current checkout for the
paired diagnostic, output comparisons and tests.

```sh
make -C native/decode -j4
make -C native/sampler
python -B -m bench.last_note "$FIXTURE" "$OUT/run.jsonl" --candidate "$MODEL" \
  --compact-decode --partial-tiles --small-nucleus --direct-trace
python -B -m bench.report_four "$OUT/run.jsonl" --fixture "$FIXTURE"
python -B -m bench.report_four "$OUT/run.jsonl" --timing
python -B -m bench.report_four "$OUT/run.jsonl" --previous "$CONTROL/run.jsonl"
python -B -m bench.roof.four_feedback "$MODEL" "$FIXTURE" > "$OUT/paired.json"
make -C native/decode ink-8859-1
TREPANNINK_TEST_CUDA=1 python -B -m unittest discover -s tests
TREPANNINK_FOUR_MODEL="$MODEL" python -B -m unittest discover -s tests -p test_four_sampling.py
python -B -m unittest discover -s bench
```
