# First token on a DGX Spark

29 December 2026 · Inkling 2 Mini release · Three passes · One client

Trepannink delivered the first token sooner than vLLM in **22 of 24**
cached tool continuations. vLLM delivered it sooner in **all 24** cold
counting pairs. Trepannink finished both workloads faster end to end
with its standard trace running.

## How long until the first token?

We start the clock before opening the loopback HTTP connection and stop
it when the client parses the first generated token ID from the stream.
This can precede the first visible text. All times are milliseconds.

| Workload | Earlier native median | New native median | New vLLM median | New native p95 | New vLLM p95 |
|---|---:|---:|---:|---:|---:|
| Counting, 14 input IDs, none cached | 156.51 | **98.35** | 68.14 | 100.07 | 85.57 |
| Lookup, 134 input IDs, 128 cached | 102.90 | **57.32** | 63.67 | 58.55 | 68.36 |

These are **37.2% and 44.3%** reductions from the
[previous 24-pair run](results/confirm-pairs.jsonl). The two native builds
were measured at different times. Only the new vLLM and new native
requests were paired with each other in this run. The paired median
difference was 30.62 ms in vLLM's favor on counting and 6.41 ms in
Trepannink's favor on lookup.

Cold means an empty **prompt cache**. Each service was already running.
A warm-up per case per service is excluded. A new length can incur CUDA
graph recording and instantiation costs. These measurements tell us
little about startup, unseen shapes, simultaneous users or longer prompts.

## What changed

The old 14-token path consumed eight prompt positions, two pairs and
one single, then ran the prediction token separately. The six-token
path after cache reuse consumed two pairs, a single and the prediction
token. Each trip revisited all 48 layer invocations.

The new decoder takes an exact block of up to 32 tokens. It groups
expert work across positions and processes attention in groups of up to
eight, maintaining causal order. It records the last row at each loop
endpoint and projects just that row to predict the first token. Both
test prompts now need a single traversal of the decoder. Each traversal
still runs all three middle passes.

The chat server also preserves the convolution state immediately before
the last prompt token. That lets the next request change the final input
without replaying the whole prompt. Reset, save and restore now touch
only the histories and live cache rows they need. [Implementation
notes](../native/decode/README.md) describe the rolling window.

We tested wider expert groups and alternative attention tiling during
development. The results varied by length. The measured build keeps
four positions per expert group and up to eight per attention group.

## Time through the last token and trace drain

| Workload | vLLM IDs/s | Trepannink IDs/s | Throughput ratio | 95% lower bound |
|---|---:|---:|---:|---:|
| Counting, 48 output IDs | 36.51 | 40.54 | 1.1104 | 1.1063 |
| Lookup, 31 output IDs | 36.04 | 40.52 | 1.1244 | 1.1207 |

The last column is the one-sided lower bound for the median end-to-end
speedup over 12 balanced blocks per workload. The [scoring rule](README.md)
assumes independent blocks. Each pair reverses the preceding pair's order.
We collected a fixed 24 pairs per case and retained all 96 requests.

The scorer also reports first-token wins and paired savings separately
for v3 service comparisons. It divides each block's summed vLLM first-token
times by the corresponding native sum. The median ratios were 0.7062
and 1.1016, with one-sided 95% lower bounds of 0.6592 and 1.0583.
These are exploratory diagnostics. The end-to-end criterion is unchanged.

## What we checked

Both services emitted the exact same free-running greedy IDs on every
request. The [audit](results/first-token-audit.json) reopened all 1,896
timed native predictions, totaling 1,543,457,760 bytes plus summaries.
The hashes of the three BF16 pass endpoints, all 200,058 FP32 scores
and chosen ID match the earlier [serial replay](results/validation.jsonl)
for each continuation. The timed path includes verification, hashing,
buffered writes and close. Separate per-layer diagnostics are off.
vLLM ran without instrumentation.

The [GPU tests](../tests/test_prompt_blocks.py) compare the predictions
and payload bytes against serial decoding. They cover every short block
length, both lanes, a changed last input across the 1,024-token wrap,
a disconnect, an early stop with queued predictions, and a sampled
continuation from a restored prefix. Five isolated chat probes also
passed using the new server default. They checked plain chat, a length
limit, streaming, a tool request and a synthetic tool result.

Timing uses the [same setup as the earlier report](release-results.md).
It compares the existing eager vLLM service with a minimal native
streaming fixture. They differ in context capacity, response format
and expert activation precision. The native fixture uses explicit
prefix reuse. The chat tests exercise incremental snapshots separately.
The tool prompt supplies a lead-in. No tool is executed. The earlier
whole-sequence numerical failures on prose and lookup remain open.
Rerunning the four-sequence validation produced exactly the previous
[records](results/validation.jsonl), including those two failures.

## Reproduce

Rebuild with `make -C native/decode -j4`. Single-stream chat now enables
block prefill by default. Use `--no-block-prefill` for paired prefill.
For direct Python use, set `Decoder(..., block_prefill=True)`.

The public timing records can be rescored on CPU. Use a local release
checkpoint on GB10 for the hardware tests.

```sh
python bench/score.py bench/results/first-token-pairs.jsonl
TREPANNINK_NUMERIC_MODEL="$MODEL" python -m unittest discover -s tests -p test_prompt_blocks.py
TREPANNINK_LANES_MODEL="$MODEL" python -m unittest discover -s tests -p test_lanes.py
```

For a new paired run and local capture audit, follow the
[replay instructions](release-results.md#scope-and-replay).
[Raw paired timings](results/first-token-pairs.jsonl) include the
workload and build identifiers. Model weights and trace payloads stay
outside the repository.

The recorded trace specification hashes the source bytes as run. In
`bench/matched.py`, `bench/token_stream.py` and `bench/sequences.py` the
final newline alone was CRLF. Git stores LF. Replacing only that final
newline with CRLF in memory when hashing reproduces the recorded value.
The two other source files match the Git blobs exactly.
