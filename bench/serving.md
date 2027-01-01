# Serving Inkling 2 Mini release

The chat process binds to IPv4 loopback. Use it with a trusted local client.
The only served model name is `inkling-2-mini`. A pinned release checkpoint
is required. Keep experimental checkpoints in a separate offline environment.
The chat server contains no tools and never executes a generated call.

The server keeps the output projection in FP32 through the softcap.
Use `--head-dtype bfloat16` to reproduce the earlier server setting.
Startup and observation frames identify the setting. The timing screens
below predate the change. See the [numerical comparison](numerics.md).

The single-stream chat server enables block prefill by default. Rebuild
`native/decode` after upgrading. Use `--no-block-prefill` for the earlier
paired prompt path. Short text prompts can now produce the first sampled
or greedy prediction directly from the last row of a block. The first
use of a new length also records a CUDA graph when graphs are enabled.
See [first-token timings and limits](first-token.md).

The cache matches token prefixes across requests to this process.
A disconnect can leave a reusable prefix. Use a separate process per
trust boundary. The multi-lane scheduler keeps one history per slot.

## Start a disposable client test

Build on a DGX Spark from the repository root. Supply the release directory
as MODEL, install NumPy and tokenizers in the Python environment and add
Pillow for inline images. Use a fresh output path. The file will contain
token IDs, which can disclose text.

```sh
make -C native/decode -j4
make -C native/sampler
export OPENBLAS_NUM_THREADS=4
umask 077
python -m trepannink.serve "$MODEL" --port 8104 --capacity 8192 \
  --block-prefill --vision --observe decisions.jsonl
```

From a second shell, run the five synthetic chat probes. The tool in the
follow-up fixture returns a constant. It never contacts an external service.

```sh
python -m bench.chat_check --model inkling-2-mini --port 8104
```

Point an isolated OpenAI chat-completions client at
`http://127.0.0.1:8104/v1`. The server accepts a local placeholder key
and performs no authentication. Keep it on a trusted machine. The process
handles GET /health, GET /v1/models and POST /v1/chat/completions. Stop with
Ctrl+C. This has no effect on a client still connected to a different port.

* Streaming uses SSE with a final finish reason, optional usage and
  `[DONE]`. Reasoning travels in `reasoning_content`. Text and automatic
  function calls have separate fields. Tool names must match the declaration.
  A length cutoff does not commit a still-open call. A client must still
  validate arguments and enforce permissions. Tool choice is prompted.
* A request can use one seed, temperature, top-p and one completion limit.
  Greedy uses the queue. CUDA sampling uses the same per-request uniform
  draw as the offline NumPy sampler. Floating-point boundaries can differ.
  Use `--cpu-sampling` for NumPy. Unsupported options can produce HTTP 400.
* Single-stream serving reuses a matching consumed history or the last
  saved prompt prefix. This is exact token-prefix reuse, with no eviction
  policy across sessions. Images disable reuse. The [CPU vision encoder](vision.md)
  accepts inline PNG, JPEG or WebP up to 256 image tokens in total.
* For independent text requests, replace `--vision` with `--lanes 2` or
  `--lanes 4`. The GPU owner fills free slots, interleaves prompt blocks
  and shares weight reads during decode. Each slot has independent KV
  and convolution histories. The two-lane scheduler reuses a matching
  consumed prefix. Four lanes also retain the previous prompt up to its
  last token. When a new user message extends a cached conversation, the
  scheduler saves the matched parent prefix separately. Sibling questions
  can reuse that prefix after one branch has added tool results. Restoring
  a shorter prefix invalidates any longer checkpoint on that lane. Every
  hit requires an exact token prefix match. The server admits up to eight
  requests with four lanes and four otherwise, including waiting requests.
  Excess traffic receives 429. A sampling exception after a verified batch
  ends only the affected request. Native state or trace verification
  failures retire the worker and require a restart.
* [The Last Note](four.md) used four text slots with `--tensor-prefill`
  and `--nvfp4-prefill`. Together with `--lanes 4` these select row-major
  expert weights. Tensor prefill changes rounding. See the
  [numerical checks](compute.md) before comparing states across modes.
  With `--partial-tiles`, the optional
  [`--linear-continuations`](four-linear.md) changes the attention
  calculation for blocks with at least 256 new prefill rows and a cached
  prefix. Enabled options appear in the observation rows. Keep them
  fixed across runs when checking a retry.
* For controlled replays, keep the cache policy fixed. The server and
  both Last Note candidate drivers accept `--no-fork-cache`. This disables
  the extra parent checkpoint while retaining prompt checkpoints. Changing
  where prefill resumes can [change seeded replies](four-forks.md).
  The two benchmark drivers also accept [`--direct-trace`](four-attention.md)
  for aligned binary writes on a local Linux filesystem with `O_DIRECT`
  support. This flag leaves the ordinary chat service unchanged.
  The server reports `fork_cache` at startup and in observer events.
* A context up to 65,536 includes both prompt and requested completion.
  Budget memory for a full cache per lane. With four prompt snapshots and
  four parent snapshots, the caches alone need about 3.22 GiB at 8,448
  positions and 10.19 GiB at 65,536. Each snapshot buffer takes about
  194 MiB on first use and remains allocated until the decoder closes.
  A single-stream snapshot needs a second full cache.
  `--packing none` saves about 1.55 GiB. On a machine with limited headroom,
  `--release-file-cache` advises Linux to reclaim clean pages of just the
  model shard after verification and again after copying. It is a hint.
* Each generated decision goes through full trace verification.
  `--observe` saves compact summaries and relative top-five logits for
  [Probability Press](../instruments/README.md). Request IDs are decimal
  strings. In concurrent runs group by request before ordering by step.
  Use the offline native CLI for permanent full vectors and scores.

For the router view, choose a fresh private file and import it in Switching
Exchange. This diagnostic collects all 48 visits per input, including the
prompt interior, and bypasses graph replay.

```sh
python -m bench.routes "$MODEL" routing.jsonl --ids 11 22 33 --continue-for 5
```

## Release checks on GB10

These are small engineering checks. No user conversations were used.

* An isolated installed Hermes OpenAI client connected over loopback to
  the release service configured for 65,536 tokens. It got the expected
  function and arguments for a synthetic color lookup. A scripted result
  produced a five-chunk streamed answer with 111 prompt tokens reused.
  It identified solid red and blue 240×240 images, repeated a seeded answer
  and recovered after an early stream close. The independent chat probes
  passed on that server. This test did not exercise a live gateway or Discord.
* One 65,535-token input plus one prediction took 818.9 seconds. Reusing
  65,534 tokens returned the same decision and payload in about 62 ms.
  This is a context boundary and replay check. It measures neither retrieval
  quality nor sustained generation at that length.
* A 285-token synthetic prompt took 4.28 and 4.26 seconds to first verified
  record using paired prefill. In between, the two 32-position block runs
  took 2.17 and 2.15 seconds. All four concatenated eight-payload hashes
  agreed. One 61-decision seeded sampling check matched between GPU and CPU.
* We also supplied the ten successive prefixes of
  `11 22 33 11 220 15 13 20 33 11` to a separate release vLLM instance
  and the native target. Greedy winners originally agreed at 9 of 10
  positions. At the first position native chose 198 and vLLM chose 220.
  The [repeat with both precisions](numerics.md) explains the change
  and corrects the original top-five overlap count to 46 of 50.

## Draft verification

Build `make -C native/mtp` and run
`OPENBLAS_NUM_THREADS=4 python -m bench.release_check "$MODEL"` with
the additional verified release MTP weights present. The probe checks all
four features against serial debug rows, including an accepted and rejected
pair. Each timed arm generates 64 greedy decisions ignoring EOS. The
comparison includes fresh prefill and consumes every record.

| Prompt | Queued seconds | CUDA draft seconds | Exact records |
| --- | ---: | ---: | ---: |
| Counting | 1.866 | 2.223 | 64/64 |
| Code | 1.823 | 2.474 | 64/64 |
| Story | 1.848 | 2.436 | 64/64 |

The seven-ID draft currently needs serial prompt taps, separate proposal
work and pairs of target evaluations. It falls back to ordinary target
decoding beyond the 8,192-position draft limit. The offline CLI makes
this path opt-in. The server uses the queued target for single-stream greedy.

## Short loopback timing screen

Two release services resident on one GB10. vLLM used the existing eager
configuration with a 65,536-token capacity and four sequence slots. The
candidate used copied, packed weights, `--release-file-cache --capacity 1024
--block-prefill --observe decisions.jsonl` and one stream. The observation
reader verified every decision and wrote measurements during timing.
Run `python -m bench.chat_times --baseline PORT_A --candidate PORT_B` and
repeat with `--answers`. Both arms used greedy, seed 77, reasoning effort
none and one nonstreaming request at a time. Time runs from the loopback
client request through the final response byte. Each service saw one first
request then three timed repeats of each question, with alternating order.

| Work | First request, vLLM / native (s) | Warm median, vLLM / native (s) | Completion tokens, vLLM / native |
| --- | ---: | ---: | ---: |
| Count to limit | 1.947 / 2.021 | 1.778 / 1.481 | 64 / 64 |
| Story to limit | 1.785 / 1.864 | 1.778 / 1.485 | 64 / 64 |
| Code to limit | 1.773 / 1.846 | 1.782 / 1.492 | 64 / 64 |
| Banana color | 1.688 / 1.733 | 1.550 / 1.328 | 55 / 55 |
| Two plus two | 1.075 / 1.373 | 1.065 / 1.050 | 37 / 43 |
| Reverse cat | 1.675 / 1.703 | 1.656 / 1.347 | 59 / 56 |

The first three tasks hit the length limit before either service returned
visible answer text. They test decision throughput. The last three stopped
naturally on the same visible answers, Yellow, 4 and tac. Native observation
frames matched across the four requests per case after removing request
IDs. There were 768 and 616 recorded decisions in the two screens.

The candidate won the warm medians and lost every first request. It reused
the prompt through the penultimate ID. The baseline did not report its
cache hits. The first request is the first in this test, with no guarantee
of an empty baseline cache. Different capacities, cache policies, possible
background traffic and different generated histories limit this small
comparison. A [matched performance claim](README.md) remains open.

## Concurrency and file mapping

A release server with two text lanes, copied weights and a 65,536-token
capacity handled four concurrent synthetic requests after a warm-up.
Four 48-decision results took 5.59 seconds together and 7.02 seconds in
sequence. All 192 observation frames matched their individual replays
after excluding request IDs. The separate native lane test compared
full trace bytes. Neither test establishes isolation under sustained load.

A prototype that read large weight matrices directly from an immutable
file mapping was slower in the warm screen (about 2.31 seconds for 64
decisions, without packing). In one cold run two of four requests diverged
from replay. A single-stream routing capture also disagreed with its replay
starting at visit 12, with different expert sets in 180 of 1,008 visits.
Subsequent probes sometimes matched completely, including one comparison
of mapped and copied weights across 12 inputs and all 338 debug rows.
A later capture localized a first difference to the expert output
([details](numerics.md)). The trigger is unresolved. The decoder now
rejects `mapped_weights=True` and always copies weights. The ordinary
CPU/GPU trace ring remains shared.
