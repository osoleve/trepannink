# Which expert work is worth grouping?

This report covers the [first tensor build](https://github.com/osoleve/trepannink/commit/dcec2ae27dd5905b796a9992bf3fb9b9ae851d9f).
See the [tuned version](tensor-tuning.md) for the latest comparison.

29 December 2026 · DGX Spark · Inkling 2 Mini release · Three passes · One client

**Prefill took 0.573 s at 1,024 tokens and 1.103 s at 2,048.** That's 8.7×
and 9.4× the throughput of the [previous build](attention-tiles.md).
The 14-token cold start is much closer. vLLM still has the lower median.
The faster arithmetic can change the decision we're trying to study,
so the new schedule is opt-in.

## What the router did

[Loop-Aware Compression](https://arxiv.org/abs/2612.43567) motivated
looking at the last shared layer separately. We counted the intersection
of the eight selected experts for the **same input token and physical
layer** on different passes. We kept all eight experts. We measured
a short counting prompt and one 2,048-ID synthetic input with its
1,024-ID prefix using the original serial decoder.

| Input | L6–16 mean retained, pass 1→3 | L17, 1→2 | L17, 2→3 | L17, 1→3 |
|---|---:|---:|---:|---:|
| Count | 5.32 | 2.93 | 3.50 | 1.57 |
| pp1024 | 5.50 | 3.55 | 2.73 | 2.17 |
| pp2048 | 5.40 | 3.60 | 2.81 | 2.34 |

The late change in routing survived the longer input. It gives us a reason
to plan from **this visit's actual assignments**. It says little about what
a particular expert computes. Even repeated assignments have new activations.

[Decoding the Skew](https://arxiv.org/abs/2607.23099) suggested varying
execution with the load on each expert. The [route counts](results/route-windows.json)
show how different the two ends of this workload are. A fixed 16-row
tile on count would do 3.67 times the assigned work after rounding each
expert up. On pp2048 that factor drops from 2.21 at 32 input positions
per window to 1.15 at 512 and 1.045 at 2,048. These are hypothetical
slot counts. We did not measure memory bus traffic.

The GPU groups routed slots by expert **inside each visit** and writes
each result to its original token and rank. A short block of 9–31 IDs uses
the ordinary dot products for experts serving fewer than eight tokens.
Busier experts get 16-row tensor tiles. At 32 or more IDs we can group
up to 2,048 positions and specialize each expert tile to 16, 32 or 64 rows.
Attention still sees only the causal prefix. Its projection batches span
at most 512 positions. The residual path reuses controller weights across
tokens and computes independent convolution outputs in parallel.

## Timings

The timed [native prefill](results/tensor-pp.jsonl) resets sequence state,
then runs from the first ID through final normalization. Reset, the output
head, observation and HTTP are outside that timer. Each length gets a warm-up
and five measurements in alternating order. An untimed extra token checks
that the probe ID and payload hash repeat within the build. The [prior
timings](results/prefill-after.jsonl) came from a separate run on the
same host. The builds differ in multiple kernels and numerical behavior.

| Input | Previous native | Tensor native | Tensor IDs/s | Native HTTP | vLLM HTTP |
|---|---:|---:|---:|---:|---:|
| pp1024 | 4.963 s | 0.573 s | 1,787 | 657 ms | 307 ms |
| pp2048 | 10.371 s | 1.103 s | 1,857 | 1,194 ms | 646 ms |

The [HTTP test](results/tensor-long.jsonl) starts before opening a loopback
connection and stops at the first parsed ID. Six pairs per length alternate
service order after warm-up, with no reused input IDs. Both services are
resident. The native fixture saves the largest 64-ID-aligned prefix ending
before the final token, then predicts on the remainder. Both engines returned
ID 274 at 1,024 and 157 at 2,048 in all timed runs. These two first IDs
say nothing about the quality of the rest of the continuation.

### Which change helped?

We ran four schedules on the **same binary** and the same fixed prompts
with the prompt-only timer above. The runs are sequential. Each cell is
the median of five measurements.

| Schedule | pp1024 | pp2048 |
|---|---:|---:|
| [Default math](results/tensor-default.jsonl) | 4.600 s | 9.602 s |
| [Tensor attention in ordinary blocks](results/tensor-attention.jsonl) | 3.554 s | 7.158 s |
| [Wide experts with ordinary attention](results/tensor-experts.jsonl) | 1.982 s | 4.264 s |
| [Both enabled](results/tensor-pp.jsonl) | 0.573 s | 1.103 s |

The default path gained about 8% throughput at both lengths over
`8bd9b25`, preserving both complete probe hashes. Turning on either option
changed the probe records. All four schedules still predicted ID 220 after
the extra input. Wide blocks also let the attention path use larger cuBLAS
projections, so adding the individual savings would miss their interaction.
The [comparison script](prefill_factors.py) checks input order, build,
configuration and stability within each schedule.

### Matched continuations

For the [short HTTP comparison](results/tensor-pairs.jsonl), every ID in
each continuation had to match. The same Spark ran one request at a time
with alternating service order. Each workload had 24 pairs after warm-up.

| Request | Native median to first ID | vLLM median | Native first | Native / vLLM IDs per second |
|---|---:|---:|---:|---:|
| Count, 14 cold → 48 | 66.70 ms | 64.34 ms | 10/24 | 41.52 / 36.52 |
| Lookup, 128 cached + 6 new → 31 | 52.59 ms | 64.55 ms | 24/24 | 40.63 / 36.04 |

The paired median gap was 2.24 ms in vLLM's favor on count and 11.29 ms
in Trepannink's favor on lookup. The original count number was 76.78 ms.
Throughput includes the entire request through completion and trace drain.
The [audit](results/tensor-audit.json) verified all 1,896 timed predictions
and 1,543,457,760 bytes. Native observation records three loop endpoints,
the full FP32 score vector and the chosen ID per generated token. The reader
reduces and writes each record before emitting the token. Per-layer debug
dumps are separate. vLLM uses quantized expert activations. Trepannink uses
BF16 activations. Only the native side does this observation work.

## The cost for an experiment

Use the default path for comparisons that require identical prior states.
Keep prefill mode, request boundaries and prefix reuse the same across arms.
Tensor-core accumulation changes rounding. Which short experts get a tile
also depends on the other tokens in the block. These effects can persist in
the KV cache. A matching first ID can hide a different latent trajectory.

We [checked 20 prompts](results/tensor-drift.jsonl) against the previous
build (`8bd9b25`). Each case contributes the initial prediction and ten more
with identical forced inputs. No prediction feeds the next step. The set
includes nested synthetic prefixes near tile and sliding-window boundaries,
three short fixtures and a structured inventory question. The 220 comparisons
are correlated and are unsuitable for estimating a general error rate.

| Comparison | First IDs changed | All argmax changes | Mean total variation | Largest total variation |
|---|---:|---:|---:|---:|
| Fast incremental vs previous | 0/20 | 6/220 | 0.0314 | 0.2027 |
| Fast direct vs previous | 0/20 | 7/220 | 0.0306 | 0.2027 |
| Fast direct vs fast incremental | 0/20 | 5/220 | 0.0150 | 0.0588 |
| Restored vs fresh fast incremental | 0/20 | 0/220 | 0 | 0 |

An incremental request saves a snapshot just before the decision token.
When a tail would use tensor arithmetic, that token is evaluated separately
so an edited last token can follow the same path. We primed the snapshot
with a different final ID, then restored it with the original final ID.
All three stored states and the complete score vector were byte-identical
to a fresh incremental request at all 220 decisions. A direct run can fuse
the last token with the rest of its prompt. The short benchmark uses direct
prediction after any explicit prefix restore. The interactive chat server
uses the incremental path. Neither run measures the full Hermes stack.

The comparisons measure sensitivity to arithmetic and scheduling. They
do not establish which prediction is more accurate.

## Reproducing it

Build `native/decode` with CUDA 13 on GB10. Use a local release checkpoint.
Keep raw captures in a private working directory. For the previous binary,
copy `bench/check_windows.py` and `bench/route_windows.py` to a worktree of
`8bd9b25` with its own native library. Use absolute paths for the checkpoint
and the shared output directory.

```sh
python -m bench.route_windows "$OUT/routes.npz" --model "$MODEL"
python -m bench.check_windows "$MODEL" "$OUT/reference.npz" --capture
# After switching back to the candidate build
python -m bench.check_windows "$MODEL" "$OUT/reference.npz"
python -m bench.prefill "$MODEL" > default.jsonl
python -m bench.prefill "$MODEL" --window 2048 > experts.jsonl
python -m bench.prefill "$MODEL" --mma-attention > attention.jsonl
python -m bench.prefill "$MODEL" --window 2048 --mma-attention > both.jsonl
python -m bench.prefill_factors default.jsonl experts.jsonl attention.jsonl both.jsonl
```

Use separate output directories for each run. An idle vLLM endpoint with
prefix caching and token IDs is required for both HTTP tests. Set `BUILD`
to the actual baseline build string. The commands use the release revision
in the published run.

```sh
python -m bench.matched "$MODEL" pairs --port 8004 --tensor-prefill --repeats 24 \
  --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 --baseline-build "$BUILD" --host gb10-release-a
python -m bench.audit_pairs "$MODEL" pairs
python -m bench.score pairs/pairs.jsonl
python -m bench.cold_sweep "$MODEL" cold --port 8004 --tensor-prefill --long --repeats 6 \
  --baseline-build "$BUILD"
```
