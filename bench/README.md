# Paired speed screen

For four-client results, see [the INK-8859-1 and full-head comparisons](ink-8859-1.md)
and the earlier [attention and trace writes](four-attention.md).
The [expert bandwidth study](four-experts.md) covers the preceding kernel change.
For the conversation cache and multi-turn methodology, see
[The Last Note](four-forks.md). It includes a closed-loop simulation and a
separate replay with identical prompts and completion budgets.

For the three-pass GB10 prompt experiments, see the
[long-prompt measurements](compute.md), [expert roofline](roofline.md) and
[tensor prefill, exact replay and numerical drift](tensor-tuning.md).
The prompt-only timer and first parsed HTTP token have different boundaries.

Can Trepannink with full capture finish the same single-stream request faster
than uninstrumented vLLM on the same GB10? This offline scorer accepts JSONL
from either a local harness or a serving harness. Use the **same boundary**
for both arms. Python 3.10+ suffices. Run from the repository root.

```sh
python -B -m unittest discover -s bench
python -B bench/score.py bench/synthetic.jsonl
```

The [example](synthetic.jsonl) deliberately exits **1**. On the fake tool case,
the candidate streams 125 tokens/s after the first token. Including prefill
and consumer drain, it delivers 8 tokens in 120 ms against vLLM's 100 ms.
That gives 0.833× speedup. No model or GPU was involved.

Exit 0 means eligible for evidence review, 1 means valid but ineligible, and
2 means malformed or incomparable input. The JSON report includes the plan,
the SHA-256 of the input file, per-case metrics and reasons for ineligibility.

## v1: exact replay

This narrower screen requires both arms to reproduce a prevalidated greedy
sequence exactly. It does not establish that a different decision is wrong.
Use v2 below to compare decisions at the same prefixes after a divergence.

Use UTF-8 JSONL with exactly the keys shown in the example. All counts and
timestamps are nonnegative integers below 2^63. Digests are lowercase hex.
Hash token sequences as concatenated unsigned 32-bit little-endian IDs
without padding, delimiters or a length prefix. Retain the actual IDs privately
for review. Record the plan **before timing**, including failed runs in the
experiment log. Never delete a failed pair or select the fastest subset.

**Line 1** is a shared plan for every request.

| Key | Value or meaning |
| --- | --- |
| `schema`, `source`, `scope` | `trepannink.paired.v1`, `measured` or `synthetic`, `end_to_end` |
| `model`, `revision`, `tokenizer_sha256`, `precision` | `Inkling-2-Mini`, immutable 40-hex model commit, tokenizer bundle digest, common weight and compute precision |
| `device`, `host` | `GB10` and stable ID of the single machine |
| `vllm_build`, `candidate_build` | Distinct immutable identifiers resolving to each engine's build, configuration and launch command |
| `sampling` | `greedy`, fixed full length, no early stopping, identical tie-breaking and no penalties |
| `trace_spec_sha256` | Digest of the reviewed capture layout, verification rules and consumer contract |
| `repeats`, `cases` | Even positive pair count per case and ordered nonempty list of cases |

Each case has a unique string `id`, `workload` (`text` or `tool`), `prefix`
(`cold` or `warm`), `prefix_tokens`, `prompt_tokens`, `prompt_sha256`,
`decode_tokens` (at least two), and `expected_sha256` of a prevalidated
greedy reference output. Count the entire rendered prompt including template
and tool definitions. Cold means zero cached tokens. Warm means the same
positive number of leading tokens cached in both arms, strictly less than
prompt length. Restore that state before **each** request. Run identical
warm-up procedures and synchronize before starting the clock.

**Subsequent lines** are serial requests in case order. Start `repeat` at zero
for each `case`. For even repeats, run `arm` values `vllm` then `candidate`,
reversing them on odd repeats. Include the actual `prompt_tokens`,
`prompt_sha256`, `prefix_tokens`, `decode_tokens`, and `output_sha256`.
Set `ok` true only for a successful full request, including validation of the
parsed call and arguments on tool cases. No external tool execution is needed.

Use one host monotonic clock in nanoseconds. `start_ns` precedes request
submission, including prefill. `first_ns` and `last_ns` record the first and
last visible generated IDs. `done_ns` follows completion, synchronization,
and consumer acknowledgement. Include all work in the agreed boundary.
Exclude setup between requests. Intervals cannot overlap.

- vLLM runs with `trace: null` and capture disabled.
- The candidate trace object reports `produced`, `consumed` (each exactly one
  logical record per generated ID, including the first), `dropped` (zero),
  `bytes` (logical payload consumed) and `drained_ns` (final barrier at or
  after the last ID, by completion). Set `verified` true only after checking
  record identity, branch and position, ordering, sampler configuration,
  sampled IDs and complete tensors against the pinned contract. The scorer
  checks a minimum of 814,060 bytes per ID for three 2,304-wide BF16 layer-17
  endpoints, 200,058 FP32 logits and a uint32 ID. Metadata is additional.

## v2: teacher-forced decisions, not free generation

Keep v1's JSONL layout, greedy selection, pairing, clock ordering and trace
checks with these changes (see `forced_run` in `test_score.py`):

- Plan: `schema: "trepannink.paired.v2"`, `scope: "teacher_forced_end_to_end"`.
  Add `boundary` (`in_process` or `service`), `oracle_build` (immutable ID
  distinct from both arms) and `tolerances` (both metrics below). Before
  timing, freeze the plan and an independent reference implementation, e.g.
  high-precision full-prefix evaluation of the pinned model. Never use one
  arm as the other's oracle or fit tolerances to the observed differences.
- Case: replace `expected_sha256` with `trajectory_sha256` and `oracle_sha256`.
  The former hashes the entire prompt including cached IDs followed by the
  N−1 forced inputs, using the ID encoding above. N is `decode_tokens`.
  The latter hashes the frozen reference artifact tying the oracle build,
  model, tokenizer and ordered prefixes to their full reference scores.
- Request: add the actual `boundary`, `trajectory_sha256` computed from the
  logical IDs actually consumed (not copied from the plan), and the digest
  `oracle_sha256` of the artifact used. All must match the plan. Record
  `incremental_calls` = N−1: prefill selects the first ID, then feed one
  prescribed ID per cached forward, never the arm's choice. No bulk scoring
  or speculative steps. Hash all N actual greedy choices in `output_sha256`.
  `ok` means the forced request succeeded; tool prefixes do not imply a
  coherent generated call. `different_output_pairs` counts unequal request
  digests, not positions. It never gates eligibility.
- Each arm reports `checked_steps` = N and `errors` with the two measured
  maxima over **all** positions. For oracle probabilities p and arm q from
  full softcapped logits (unit-temperature softmax, no filtering), and
  actual chosen ID y, use `max_tv` = maximum of ½ Σ |p−q| and `max_regret` =
  maximum of max(p) − p[y]. Reject nonfinite tensors before reduction.
  Errors must be finite numbers in [0,1]; limits in [0,1). Each arm's
  `worst_errors` across repeats must be at or below both declared limits.

Time submission through synchronization including prefill, forcing, selections,
candidate capture, verification and final drain. Include transport and parsing
on both sides for `service`. Keep independent scoring outside both clocks:
use captured records or a matched untimed validation replay for the untraced
baseline; require the same build, cache setup, trajectory and arm-local
decision digest. Retain the per-step evidence privately. If replay cannot
be matched, do not qualify the run. The scorer cannot authenticate summaries,
oracle independence, preregistration or actual execution. Report only
`forced_steps_per_s` and speedup for this fixed workload, not free-generation
throughput, tool success or general model quality.

## v3 · Exact service continuations with explicit arithmetic

The [release screen](release-results.md) uses the same exact greedy
output, balanced order and verification requirements as v1. It asks a
deployment question. How fast do two actual serving configurations
finish a fixed continuation when their expert activation formats differ?
V1's common compute precision is a separate question.

* Set `schema` to `trepannink.paired.v3`, `scope` to
  `exact_service_continuation`, and `precision` to an object specifying
  shared `weights` and `head` and distinct `vllm` and `candidate` formats.
  The scorer requires all four strings. Only the tested exact outputs
  qualify. Do the numerical comparison independently.
* [matched.py](matched.py) submits the same streaming request to each
  loopback service. It accepts IDs from the response, checks the echoed
  prompt, compares every output ID, parses the scripted call, and checks
  the reported counts. The vLLM query/hit counter deltas must equal
  prompt length and the planned reuse count. Other traffic can invalidate
  a run. A unique salt separates cold requests. A common salt allows a
  primed prefix on each server for the warm case.
* [token_stream.py](token_stream.py) is a single-client benchmark fixture
  for fixed-length, synthetic ID requests. It records every payload,
  selected ID and summary, closes both output files and acknowledges the
  trace before completing the stream. File close includes buffered writes
  to the OS. It does not guarantee power-loss durability.
* [audit_pairs.py](audit_pairs.py) reopens the captured bytes and verifies
  the request evidence and observation frames, including warm-ups.
  Keep the output directory private. For the two release workloads,
  budget about 1.6 GB for a 24-pair run.

## Decision and limitations

Require measured data, cold text and warm tool cases, and at least 12 pairs
per case. Every planned case must pass both checks below.

1. Total vLLM elapsed time divided by total candidate elapsed time exceeds 1.
   Equal token counts make this the end-to-end throughput ratio.
2. Group consecutive even and odd pairs into balanced ABBA blocks. Compute
   the same elapsed-time ratio within each block. The one-sided 95% lower
   confidence bound for the population median must exceed 1. Use the largest
   one-based rank k with P[Binomial(blocks, 0.5) < k] ≤ 0.05. Report null
   when no rank qualifies. With six blocks, even the slowest must win.

This bound assumes independent, identically distributed blocks. Inspect raw
timings for thermal drift, cache leakage and correlated noise. For v1, time to first
token (median and nearest-rank p95), post-first throughput (remaining IDs
divided by first-to-last time), and time after the last ID are diagnostics.

The scorer checks internal consistency. It cannot authenticate a source label,
observed hardware, tensor contents, cache state or fidelity of timing hooks.
Before making a claim, independently review the preregistered suite, machine
and build logs, vLLM tuning, reference IDs, trace evidence and consumer checks.
Scope any claim to those tested settings. Kernel timings, simulated records
and transport-only runs belong in separate research reports.
