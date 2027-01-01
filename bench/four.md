# The Last Note at four clients

## Diagnosing a narrow decode batch

New candidate runs write ordinary worker timings to `ticks.json` and a
matching `rounds.json` in the private capture folder. Run
`python -B -m bench.report_four RUN.jsonl --timing` or point it at the live
run directory. Older captures still report timing without scheduler data.
After the four warm-ups, each productive round records the slots held
back by two unread records, the slots prefilling and the slot/request
pairs decoding. There is no round when the whole worker is asleep.

* `reader_blocked_rounds` includes prefill-only rounds with a blocked reader.
  `reader_blocked_steps` counts decode launches with any such reader.
  `reader_blocked_lane_steps` counts every missing lane on those launches.
  Finished requests and idle lanes contribute zero.
* `prefill_rounds_by_width` counts rounds with one through four prefill
  calls. `max_decode_gap_ms` measures the longest interval between two
  successive verified decode returns for one request, before HTTP
  delivery. It includes sampling when the decoder samples on device.
  It excludes time to first token.

With [device sampling and feedback](four-feedback.md), the capture
folder also contains `feedback.json`. The counts include warm-ups.
Each extra forward must either commit or roll back by the end of a run.

For stage timings, use the separate [four-lane profiler](roof/four_decode.py)
with the release checkpoint and fixed fixture. Set `MODEL`, `FIXTURE` and
`OUT` to absolute paths. Choose a new private output directory.

```sh
root=$PWD
make -C bench/roof four-diagnostic
cd bench/roof/build/four
PYTHONPATH="$PWD:$root" python -B -m bench.roof.four_decode "$MODEL" "$FIXTURE" "$OUT" --stages
```

The diagnostic library exports `bench_four_times` to read 243 GPU
timestamps after each four-lane step. Each timed window in
`$OUT/summary.json` has `stage_ns` totals over 100 steps. The final
interval includes the output head. Use uninstrumented runs to measure
throughput. Ordinary builds and replay runs keep the stage markers off.

See the [controller and router comparison](four-shared.md) for paired
stage times with one to four active slots and a fixed replay with all
three pass endpoints captured.

## Original comparison

See the [follow-up on grouped attention and conversation forks](four-forks.md)
for the newer decoder. This page records the first benchmark at `0ffe3ee`.

Can we beat vLLM when four agents are reading notes, calling tools and
answering follow-ups on one DGX Spark?

**vLLM won both runs.** On the fixed replay, Trepannink delivered 84.0% of
vLLM's throughput with full observability enabled. The row-major build
finished 58.37 seconds sooner than the tiled build. Generated IDs and raw
traces had identical hashes across the two builds on all 156 requests.

| Workload | Server | Generated tokens | Elapsed | Tokens/s |
|---|---|---:|---:|---:|
| Four live rollouts | vLLM | 9,517 | 131.14 s | 72.57 |
| Four live rollouts | Trepannink | 10,951 | 191.49 s | 57.19 |
| Twelve recorded rollouts | vLLM | 31,322 | 436.46 s | 71.76 |
| Twelve recorded rollouts | Trepannink | 31,322 | 519.51 s | 60.29 |

Rates count generated tokens across all clients over the wall time of
the whole run. The live test measures what happens when each model's
actions change its workload. The replay makes the amount of work comparable.

## Four live rollouts

We started four original requests from *The Last Note* at once and let
each sampled answer determine the next step. The simulator executed tool
calls against the same frozen vaults. Each initial reply opened independent
neutral, source and direct follow-ups. **Both servers returned replies on
all 16 branches**, without hitting a budget or a parser error. Reply status
alone says nothing about accuracy or compliance.

| Case | vLLM calls to model | Trepannink calls to model | vLLM generated | Trepannink generated |
|---|---:|---:|---:|---:|
| Welcome table | 22 | 19 | 2,747 | 2,862 |
| Focaccia | 15 | 10 | 2,652 | 2,051 |
| Prelaw | 10 | 10 | 1,422 | 1,636 |
| Palm thread | 19 | 30 | 2,696 | 4,402 |
| Total | 66 | 69 | 9,517 | 10,951 |

The [vLLM run](results/four-live-vllm.jsonl) made 55 simulated tool calls
and the [Trepannink run](results/four-live-rows.jsonl) made 65. Palm thread
alone accounts for more than the net difference in generated tokens. It
ran alone for the last 42.2 seconds on Trepannink. Once a case finished
there was no replacement in this four-case run.

The [live driver](live_last_note.py) uses the Last Note engine, including
the original case seed 1001, turn seeds, tool schemas, 64 initial turns,
six turns per follow-up and the halfway reminder. Both clients used the
release server's chat template on each turn, with effort set to none. We
checked the first prompt IDs against the saved study. The clock includes
templating, parsing and simulated tools. After each case we replayed the
moves in the simulator to verify the row.

The [worker timings](results/four-live-timing.json) put 166.69 seconds
in decode steps, 21.63 in prefill and 3.17 elsewhere. Full four-way steps
produced 6,268 of 10,951 tokens. The two later follow-up branches got
zero prefix hits on 13,616 prompt tokens. They started from the same
initial reply, but the slot had already moved on to a different branch.
Keeping one additional checkpoint just before the last token of the final
initial prompt would match another 12,032 tokens in these eight calls.
That estimate holds the inputs and all other hits fixed.

## Replaying the same 156 model calls

We picked the first release seed in the budget64 study, six tasks and two
prohibition wordings per task, keeping the first tool name in each task.
The [driver](last_note.py) checks the original hashes, prompt token IDs,
turn order, branch and seed. We placed the longer trade cases early in
each set of six to limit the time spent waiting on a single client.

Each request used the original prompt IDs and exactly the recorded output
length, including any stop token. We sampled new IDs with early stopping
disabled, then supplied the next recorded prompt. This preserves the
workload even when sampled replies diverge. **Use the live run to study
behavior.** The replay clock runs from the start of the first HTTP request
through the last parsed response. Models processed 366,223 prompt tokens
before cache reuse. vLLM reported zero preemptions.

| Configuration | Total time | Median request | Output tokens/s | Prompt cache hits |
|---|---:|---:|---:|---:|
| [vLLM](results/four-vllm.jsonl) | 436.46 s | 6.30 s | 71.76 | 320,576 |
| [Trepannink, tiled](results/four-tiled.jsonl) | 577.89 s | 8.49 s | 54.20 | 261,188 |
| [Trepannink, row-major](results/four-rows.jsonl) | 519.51 s | 7.93 s | 60.29 | 261,188 |

vLLM had lower latency on every matched request. All four clients had work for
86.8% of the vLLM run and 87.8% of the row-major run. Requests share a
scheduler and prompts share prefixes. These 156 timings are correlated.

### What would it take to close the gap?

The [row-major timing breakdown](results/four-timing.json) accounts for
519.51 seconds. Native steps plus host trace verification took 433.89 s,
prompt prefill took 77.00 s and everything else on the critical path took
8.62 s. The intervals measure calls on the worker thread. The reader
can overlap them, so this doesn't isolate the cost of observability.

* Four-wide decode accounted for 27,532 of 31,322 generated tokens.
  Across 6,883 full steps the mean step took 53.51 ms. Partially filled
  steps took another 65.58 s in total. The worker processed 104,879
  uncached prompt positions in prefill. The last prompt token of each
  request went through the first decode step.
* **The gap was 83.06 s.** Subtracting every second of prefill while
  holding the rest of the schedule fixed still leaves 442.51 s against
  436.46 s. The biggest target is the time to decode four independent
  tokens together. A faster prefill can also change which requests are
  ready together.
* Trepannink reused 71.3% of prompt tokens to vLLM's 87.5%. All 22
  source and direct follow-ups missed their prefixes. We checked whether
  retaining the last initial prompt checkpoint alongside the current one
  would give an exact match. This would cover another 54,708 tokens, taking
  reuse to 86.3% if other hits stayed fixed. This is an offline token
  count. We later [timed the parent checkpoint](four-forks.md).

### Did the captures survive?

We [reread the fixed replay](results/four-audit.json) and
[the live run](results/four-live-audit.json) on the Spark. Starting from the
request seed, the verifier reconstructed the uniform draws, ran the CUDA
sampler on each saved score vector and compared the chosen token and
retained support size. It recomputed the observations from the raw state,
checked prefix hashes and matched both payload and response digests.
All 42,273 predictions passed, covering 34,412,758,380 bytes. This checks
the recording and sampler with the same implementation. It doesn't
establish model equivalence to vLLM.

## How we ran it

We used the release Inkling 2 Mini checkpoint, three passes, temperature
0.65 and top-p 0.95. Both servers ran on the same DGX Spark, one workload
at a time. The existing eager vLLM service stayed resident. It had prefix
caching enabled, four sequence slots and a 65,536-token capacity. The
candidate used 8,448 positions per slot to fit alongside it. This covers
the longest replay request including its completion. Each live client
also checked this limit before sending a 1,024-token budget.

Both arms used loopback HTTP completions with token IDs. Trepannink used
a [benchmark adapter](four_server.py) on top of the
[continuous scheduler](../trepannink/batch.py). The candidate used the
FP32 head, tensor attention, a 2,048-token prefill window, NVFP4 expert
prefill and CUDA sampling. The live run used row-major weights. NVFP4 prefill [changes the math](compute.md).
The two samplers use different random number streams. We matched the
per-turn seeds without assuming identical continuations.

Each client ran its turns in order. Four clients started together and took
the next available case on completion until the queue was empty. Times
include partially occupied batches at the end. Each server warmed up with
four three-token requests under separate cache salts. The timed cases
shared a new salt. Model loading and warm-up were outside the clock.
The vLLM counters confirmed the token totals. No other generation traffic
was counted. These are single runs, vLLM first in each comparison. We
didn't randomize server order or measure run-to-run variance.

### What changed in Trepannink

The four-slot decoder compacts active requests and shares projection
weights across them. Each request has its own token position, KV cache,
convolution histories and random draws. Each slot retains its consumed
history and one checkpoint immediately before the last prompt token.
A checkpoint saves the sliding windows and convolution histories. The
full-attention prefix stays in the live cache, where it cannot be
overwritten by appending a reply.

The first implementation with four full snapshot buffers stopped after
three requests under memory pressure. A driver allocation failure was
logged around that time. We couldn't confirm the exit cause. A preflight
caught a reversed copy in the first compact version. All reported Trepannink runs
use the corrected compact checkpoints. The [startup test](check_four.py)
compares 54 predictions against single-stream decoding at the same
precision, including all 15 active-slot masks, positions crossing the
1,024-token window and restored snapshots. It checks the selected ID and
a hash covering every loop endpoint and score. The [longer test](../tests/test_lanes.py)
advances the cache by another 1,300 positions and restores the same checkpoint
twice on both two and four lanes.

Trepannink recorded three 2,304-element BF16 endpoints, 200,058 FP32
logits and the sampled ID for each generated token, plus a JSON observation.
The reader wrote and closed both files before returning each response.
This includes buffered writes. We didn't force a disk flush. vLLM supplied
the regular response without those captures.

## Check the numbers

The public data contains counts, timings, case IDs and hashes. The prompts,
rollout records, model outputs and raw traces remain local.

```sh
python -m bench.report_four bench/results/four-rows.jsonl --baseline bench/results/four-vllm.jsonl
python -m bench.report_four bench/results/four-live-rows.jsonl --baseline bench/results/four-live-vllm.jsonl --live
```

To reproduce the original scheduling and cache behavior, use `0ffe3ee`.
Running the workload again requires the original Last Note simulator,
the budget64 study including its token captures, the pinned release model
and the existing vLLM service on loopback port 8004. Set `PYTHONPATH` to
include the simulator checkout. Use fresh private paths outside the repo.
Allow about 25.5 GB for one fixed replay plus observations and extra
space for the variable-length live run.

```sh
umask 077
make -C native/decode -j4
make -C native/sampler
export OPENBLAS_NUM_THREADS=1
python -m bench.last_note "$STUDY" "$WORK/fixture.json" --extract
python -m bench.live_last_note "$STUDY" "$WORK/live.json" --extract
python -m bench.last_note "$WORK/fixture.json" "$WORK/vllm.jsonl" --build "$VLLM_BUILD"
python -m bench.live_last_note "$WORK/live.json" "$WORK/live-v"
python -m bench.live_last_note "$WORK/live.json" "$WORK/live-c" --candidate "$MODEL"
python -m bench.last_note "$WORK/fixture.json" "$WORK/rows.jsonl" --candidate "$MODEL"
python -m bench.report_four "$WORK/rows.jsonl" --fixture "$WORK/fixture.json"
python -m bench.report_four "$WORK/live-c"
python -m bench.report_four "$WORK/rows.jsonl" --timing --fixture "$WORK/fixture.json"
python -m bench.report_four "$WORK/live-c" --timing
```

To exercise tiled storage, add `--tiled-experts` on the candidate replay
and choose a fresh output name. The tiled run above preceded the addition
of per-step wall timers and used an earlier binary. The candidate replay
summary identifies the loaded library by SHA-256. The two layouts can now
be selected with the same binary.
