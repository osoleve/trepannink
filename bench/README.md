# Paired speed screen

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

## Collection contract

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
timings for thermal drift, cache leakage and correlated noise. Time to first
token (median and nearest-rank p95), post-first throughput (remaining IDs
divided by first-to-last time), and time after the last ID are diagnostics.

The scorer checks internal consistency. It cannot authenticate a source label,
observed hardware, tensor contents, cache state or fidelity of timing hooks.
Before making a claim, independently review the preregistered suite, machine
and build logs, vLLM tuning, reference IDs, trace evidence and consumer checks.
Scope any claim to those tested settings. Kernel timings, simulated records
and transport-only runs belong in separate research reports.
