# Inkling 2 Mini release on GB10

29 December 2026 · Three passes · One client

Trepannink recorded the full standard trace and beat our uninstrumented
vLLM service on two fixed continuations in the longer repeat. **vLLM
returned the first token sooner on both.** Both services generated all
79 expected IDs on every repetition. The broader numerical check failed
on two of four sequences. Keep these results separate when deciding what
to run.

## What matched

We evaluated every prefix of [four fixed sequences](sequences.py),
including predictions *inside* the prompts. The primary reference was
Transformers eager, one token at a time with its cache. We also ran the
same weights in one causal forward without a cache. The reference loads
the selected experts on demand with Transformers' dequantizer, preserves
the stored scale precision and uses a float32 output projection. Each
position has 48 layer visits across three passes through the middle.

We set limits before collecting the reference activations. Total variation
(TV) is half the L1 distance between the two softmax distributions at
temperature one. Regret is the reference probability of its best token
minus its probability of the native choice. We required maximum TV at
most 0.05 and maximum regret at most 0.02 against cached eager. These are
engineering targets. We also checked finite values, repeatability and
router agreement on identical inputs.

| Sequence | Positions | Same greedy ID | Max TV | Max regret | Cached vs bulk reference max TV | Screen |
|---|---:|---:|---:|---:|---:|---|
| Original anchor | 10 | 10 | 0.02767 | 0 | 0.03393 | Pass |
| Prose | 18 | 18 | 0.11676 | 0 | 0.04948 | Fail |
| Counting | 61 | 61 | 0.02044 | 0 | 0.02899 | Pass |
| Tool lookup | 164 | 156 | 0.76605 | 0.32641 | 0.91001 | Fail |

All eight disagreements with cached eager were inside the lookup prompt.
The biggest TV occurred at zero-based position 76 and the largest regret
at 79. Even the two eager runs differed on 11 lookup winners. That
sensitivity leaves the native discrepancies unresolved.

On the **generated** portion, native and both reference paths matched
48/48 counting and 31/31 lookup IDs. Native max TV against cached eager
was 0.008037 and 0.000100 respectively, with zero regret.
[Validation records](results/validation.jsonl) include both comparisons.

### Where the difference accumulates

Native graph replay reproduced all 338 recorded state rows and the
prediction payload at every position. Given the same cached reference
inputs, the router picked the same eight experts on all 12,144 visits.
Maximum absolute errors were 1.79e-7 on corrected scores and 1.44e-6 or
less on mixing weights, inside the 2e-5 limit. Isolating the output head
gave max TV below 0.000004. With each engine computing its own states on
the same token IDs, the expert sets differed on 3,334 visits.

In a [follow-up replay](localize.py), we substituted the current token's
48 feed-forward outputs from cached eager, rebuilt the preceding history
with reference inputs, or did both. Here is the largest TV across the
sequence in each condition.

| Sequence | Native | Replace current MLP outputs | Rebuild history | Both |
|---|---:|---:|---:|---:|
| Prose | 0.11676 | 0.00849 | 0.03958 | 0.00317 |
| Tool lookup | 0.76605 | 0.51388 | 0.59281 | 0.04376 |

Both paths matter in this diagnostic. The substitutions use reference
activations at inference time. They do not establish a unique cause or
fix the production computation. [Per-position results](results/localize.jsonl)

## End-to-end speed

The original decoder at `3d5bab1` staged the loop endpoints before
publication. The optimized build read them directly from persistent
state rows and processed unpadded groups of 8, 16 and 24 prompt tokens
in addition to 32 on either lane. We measured the changes together.
Only five positions precede the first prediction after restoring the
lookup prefix, so the shorter blocks never run on that timed path.

Rates include prompt processing and trace completion. Columns with two
values give **vLLM / Trepannink**. Each row stands on its own.

| Build and run | Workload | Pairs | Generated IDs/s | Median first token (ms) | Ratio | 95% lower bound | Speed check |
|---|---|---:|---:|---:|---:|---:|---|
| [Original](results/original-pairs.jsonl) | Cold counting | 12 | 36.58 / 37.09 | 60.1 / 203.4 | 1.0140 | 1.0080 | Pass |
| Original | Warm lookup | 12 | 36.03 / 38.36 | 62.3 / 103.3 | 1.0647 | 1.0602 | Pass |
| [Short blocks](results/short-pairs.jsonl) | Cold counting | 12 | 36.52 / 37.87 | 64.8 / 155.8 | 1.0371 | 0.9930 | **Fail** |
| Short blocks | Warm lookup | 12 | 35.94 / 38.45 | 62.5 / 103.3 | 1.0699 | 1.0627 | Pass |
| [Same binary, repeat](results/confirm-pairs.jsonl) | Cold counting | 24 | 36.60 / 38.68 | 61.7 / 156.5 | 1.0568 | 1.0549 | Pass |
| Same binary, repeat | Warm lookup | 24 | 36.03 / 38.37 | 62.0 / 102.9 | 1.0648 | 1.0602 | Pass |

After seeing the short run miss on one of six counting blocks, we chose a
fresh fixed 24 pairs per case. All runs and losing blocks are included.
The repeat used the same optimized binary. The [scoring rule](README.md)
requires both aggregate speedup and the one-sided 95% lower bound for
the median balanced block speedup to exceed one on each case. Pairs
alternate order to form ABBA blocks. The bound assumes independent,
identically distributed blocks and applies per case. It has no correction
for multiple runs or choosing a repeat. These repeated prompts tell us
little about variation across real tasks.

After the first token in the longer repeat, counting ran at 37.67 / 43.34
IDs/s and lookup at 37.60 / 42.56. Shorter answers could easily favor
vLLM given the difference in time to first token.

### What was timed

* Both services stayed resident on the same GB10. Each received the same
  streaming completion request over loopback, one at a time, using
  token IDs, greedy decoding, seed 77, fixed length and ignored EOS.
  An untimed pilot checked that the synthetic continuations agreed. No
  target ID was forced during timing.
* Counting starts with `1, 2, 3, 4, 5,` and continues through 21. It has
  14 prompt IDs and 48 generated IDs, with fresh cache salts. Lookup has
  134 prompt IDs with 128 primed and 31 generated. Its prompt supplies a
  short assistant lead-in and an opening message marker. The model must
  finish a parseable `lookup_color` call for the cube and both closing
  tokens. This measures continuation. Choosing a tool autonomously and
  executing it are outside the test.
* A one-token warm primer and one warm-up per case per arm are excluded.
  We checked vLLM cache counter deltas and native receipts for each
  measured request. The clock includes the client request, parsing the
  full stream, trace drain, file close and ID and call checks. Counter
  queries, the evidence log and the subsequent audit run outside it.
* Native captured three 2,304-element BF16 loop endpoints, 200,058 FP32
  scores and a uint32 chosen ID per prediction. That is 814,060 bytes
  plus observation summaries. Hashing, validation and buffered writes
  are timed. There is no per-trace disk sync. Optional internal layer and
  router diagnostics ran separately during validation.
* Across all runs we reopened 3,792 measured decisions (3,086,915,520
  binary bytes), recomputed argmax and checked summaries using the same
  observer. The [audit hashes](results/audits.json) match scalar native
  replay on a second GB10, byte for byte per continuation. vLLM supplied
  only token evidence for comparison. The public files contain timings
  and derived records. Rechecking the raw bytes requires a local rerun.

### Scope and replay

We compared our existing eager vLLM build
`0.35.0rc1.dev848+gfde35c463` (fingerprint `e86f3924`, context 65,536,
four sequences, utilization 0.76, prefix caching and Inkling tool and
reasoning parsers) to a [minimal native streaming fixture](token_stream.py)
with capacity 512, losslessly packed attention and head weights, block
prefill and pipelined capture. The native server has a simpler response
format. Both use the same release weights and FP32 readout. vLLM
quantizes expert activations and native uses BF16. The v3 service test
allows that difference explicitly. The existing common-precision v1
test remains separate. We have no general chat, concurrency, long-context
or other-checkpoint speed result here.

From the repository root, the public timings can be rescored on CPU.
The middle command should exit 1 for the missed bound.

```sh
python bench/score.py bench/results/original-pairs.jsonl
python bench/score.py bench/results/short-pairs.jsonl
python bench/score.py bench/results/confirm-pairs.jsonl
```

For the numerical run, point `MODEL` at a local release snapshot. Use
the pinned Transformers 5.24.1 implementation with PyTorch 2.14.0+cu130,
Accelerate, NumPy, Safetensors and Tokenizers. Use fresh private output
directories. The validation command exits 1 on the two failed screens.

```sh
make -C native/decode -j4
python -m bench.eager_release "$MODEL" "$REF"
python -m bench.validate_release "$MODEL" "$REF"
python -m bench.localize "$MODEL" "$REF"
TREPANNINK_NUMERIC_MODEL="$MODEL" python -m unittest discover -s tests -p test_prompt_blocks.py
```

For a fresh timing run, use an otherwise idle local vLLM service named
`inkling-2-mini` with prefix caching, token IDs and metrics enabled.
Set `PORT` and an accurate `BUILD` label for that service. The driver
starts the native fixture. Allow about 1.6 GB for captures.

```sh
python -m bench.matched "$MODEL" "$RUN" --port "$PORT" --host gb10-release-a \
  --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 --baseline-build "$BUILD" --repeats 24
python -m bench.audit_pairs "$MODEL" "$RUN"
python bench/score.py "$RUN/pairs.jsonl"
```
