# How much sorting does the very next token need?

The next token in The Last Note often has an easy job. For 21,881
of our 31,322 fixed draws, the first token alone cleared top-p.
In the widest draw we kept 24. The sampler still sorted all 200,058
scores each time.

After testing [shared value reads](four-values.md), we tried changing
the sampler independently. The score vector already exists for every
decision. That let us test the new code against the previous run before
loading the model.

## The short list

At temperature 0.65 and top-p 0.95 we need two answers. How far down
the ranked list do we have to go to cover 95% of the probability?
Which token does the original random draw pick within that set?

The [new CUDA path](../native/sampler/sampler.cu) computes the maximum
score and sums the probability weights of **every token**. At the same
time it collects IDs whose scores are within seven temperature units
of the maximum. Any token outside this list ranks below everyone on
it. If 64 IDs suffice to hold the list, each thread can rank one
of them by counting how many others have a higher score or an equal
score and a smaller ID. The order in which threads found the tokens
doesn't matter.

When the list reaches top-p, we can walk just that prefix and use the
same uniform draw. When it falls short or overflows, we run the
original radix sort on the untouched logits. We also fall back near
either decision boundary because the FP64 sums use different
addition orders. The guard is `1e-8` in absolute probability. A full
support request (top-p 1) goes directly to the original sampler.

## Replaying a decision

The [first sampler comparison](results/four-nucleus-samples.json)
ran both implementations on each saved FP32 score vector with its
recorded settings and uniform. We alternated which ran first and
checked **both** the token ID and retained count against the trace.
The shortcut avoided 31,321 sorts. Across all 31,322 draws, the
original sampler took 5.573 s and the candidate took 3.491 s. That's
37.4% less time inside the synchronous Python calls, including input
validation and transfers. File reads, model inference and all the
other work of serving a request are outside that comparison.

The [sensitivity test](results/four-nucleus-sweep.json) reused the
middle prediction of each of the 156 fixed requests. At each setting
we ran both orders on every request and compared token and support
against the full sort. The same recorded scores and uniforms let us
change temperature and top-p without the following prompts changing.
These are 156 distinct prediction positions replayed twice per setting.

| Temperature | Top-p | Sorts avoided / 312 | Original mean | Short list mean |
|---:|---:|---:|---:|---:|
| 0.65 | 0.95 | 312 | 190 µs | 121 µs |
| 0.65 | 0.9999 | 204 | 189 µs | 167 µs |
| 1.00 | 0.95 | 312 | 189 µs | 121 µs |
| 1.50 | 0.95 | 302 | 188 µs | 125 µs |
| 2.00 | 0.95 | 232 | 190 µs | 155 µs |
| 0.65 | 1.00 | 0 | 192 µs | 191 µs |

Every token and retained count agreed. On the complete repeat of
31,322 draws the only fallback had 72 candidates inside the window
and a final nucleus of 24. Over the full run we saved 2.13 s inside
the sampler on that repeat. The margin around CDF comparisons is an
engineering guard. These checks don't prove agreement for arbitrary
logits or hardware.

We also replayed every decision in the [previous live simulator
run](results/four-bounded-live.jsonl) with the two samplers. They
agreed on all [12,405 tokens and support sizes](results/four-nucleus-live.json)
and the candidate skipped every sort. Total sampler time fell from
2.161 to 1.362 s. We didn't run a new live trajectory.

## Four clients from start to finish

**434.30 seconds with the full trace.** This run finished 2.16 s
ahead of the historical untraced vLLM run. The lead is small enough
that run-to-run variation could explain it.

| Fixed replay | Wall time | Tokens/s | Four-token decode step |
|---|---:|---:|---:|
| [Historical vLLM](results/four-vllm.jsonl) | 436.46 s | 71.76 | — |
| [Previous Trepannink](results/four-bounded.jsonl) | 441.05 s | 71.02 | 47.27 ms |
| [Short list enabled](results/four-nucleus.jsonl) | 434.30 s | 72.12 | 46.66 ms |

Each engine took the same 12 cases, 156 prompts, response lengths and
seeds, producing 31,322 tokens. Both Trepannink runs used the same
release decoder binary, compact keys and scales, partial prefill tiles,
direct writes, and 315,855 cached prompt tokens. Between the two builds,
[every request](results/four-nucleus-comparison.json) had an identical
cache boundary, sampled output hash and trace hash. Each prediction
includes all three BF16 loop endpoints and the entire FP32 vocabulary.
The [independent audit](results/four-nucleus-audit.json) read 25,497,987,320
bytes back, used the original sampler on every draw and checked each
observation, including its retained count. The vLLM comparison matches
workload and length. It doesn't establish equal numerical outputs.

### Can we credit the sampler with beating vLLM?

We can credit the short list with saving about two seconds of sampler
work in the separate replays. The difference in wall time between
our own runs was much larger. The [previous](results/four-bounded-timing.json)
and [new worker clocks](results/four-nucleus-timing.json) put the
difference in three places.

| Elapsed time | Previous | Short list enabled | Time saved |
|---|---:|---:|---:|
| Prompt processing | 46.29 s | 47.23 s | −0.94 s |
| Decode at all widths | 386.71 s | 381.53 s | +5.18 s |
| Everything else, including sampling | 8.05 s | 5.55 s | +2.50 s |
| Total | 441.05 s | 434.30 s | +6.75 s |

The sampler runs **outside** the timed decode step. Holding the earlier
prompt processing and decode times fixed and substituting the entire
new remainder gives 438.54 s. That's still behind vLLM. A changed
cadence can affect scheduling and memory traffic, but we didn't
isolate what made the unchanged decoder run faster.

The previous run had 6,894 four-token steps and this one had 6,895.
Weighting the [new context-bin means](results/four-nucleus-context.json)
by the [previous counts](results/four-bounded-context.json) gives
46.656 ms, essentially identical to the observed mean. The 4,097–5,120
bin fell from 47.83 to 47.13 ms. These are coarse bins, with different
possible combinations of prompts and experts. The [1 Hz log](results/four-nucleus-health.json)
across the worker including warm-up shows a 2,392 MHz median SM clock,
a peak temperature of 84 °C, no reported thermal or power-cap flags
and no swap-outs. We lack the same measurements for the earlier run.

Keep the option for concentrated distributions. For a speed claim
we'd alternate whole runs of both engines on the same idle Spark.
The stricter 43.75 ms decoder goal is still **2.91 ms** away.

## Reproduce

The [sampler guide](../native/sampler/README.md) describes the switches.
Run `python -m bench.roof.nucleus_report` to check the saved public
measurements. The raw captures stay on the Spark. For a fresh run,
use the [same private fixture](four-partial.md#reproducing-the-measurements),
a new output directory with at least 30 GB free for the fixed captures,
and a GPU without another model serving. `CONTROL` and `LIVE` refer to
the previous fixed JSONL (alongside its `.captures` directory) and
the previous live simulator directory respectively.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
make -C native/sampler
make -C native/decode -j4
TREPANNINK_TEST_CUDA=1 python -m unittest discover -s tests -p test_gpu_sampling.py
python -m bench.roof.nucleus_replay "$CONTROL"
python -m bench.roof.watch_run "$WORK/private-hz.jsonl" -- \
  python -m bench.last_note "$FIXTURE" "$WORK/fixed.jsonl" --candidate "$MODEL" \
    --direct-trace --compact-decode --partial-tiles --small-nucleus
python -m bench.roof.four_context "$WORK/fixed.jsonl"
python -m bench.report_four "$WORK/fixed.jsonl" --previous "$CONTROL"
python -m bench.report_four "$WORK/fixed.jsonl" --fixture "$FIXTURE" --timing
python -m bench.report_four "$WORK/fixed.jsonl" --fixture "$FIXTURE"
python -m bench.roof.watch_run --summary "$WORK/fixed.captures/ticks.json" "$WORK/private-hz.jsonl"
python -m bench.roof.nucleus_replay "$LIVE"
python -m bench.roof.nucleus_replay "$WORK/fixed.jsonl" --sweep
```
