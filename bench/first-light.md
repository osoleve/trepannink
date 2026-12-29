# First hardware check · 29 December 2026

**Result** — We can capture a complete three-pass decision on GB10 and read
it back on the CPU. Our first eight-token continuation disagrees with the
one from the serving stack. The two runs fail the paired speed test's entry
conditions.

## The tiny prompt

We submitted token IDs `[11, 22, 33]` directly to the TML-d24 research
checkpoint. No chat template, tool dispatch, prefix reuse or early stopping.
One request at a time, greedy, eight output IDs, one warm-up request per
path, three measured requests per path. Each rate is eight divided by the
median request time. These are separate smoke tests taken in sequence.

| Path | Elapsed seconds in run order | Median tokens/s |
| --- | --- | ---: |
| Existing vLLM service, capture off | 0.237472, 0.235236, 0.236248 | 33.86 |
| Trepannink eager reference, capture and verification on | 1.262799, 1.260701, 1.230643 | 6.35 |

The service used the local completions API on a private Unix socket with
`add_special_tokens=false`, `ignore_eos=true` and `return_token_ids=true`.
Its clock included request submission and response parsing. It used vLLM
build `7cb5dae22` with Inkling quantization, FlashAttention and specialized
convolution. The in-process reference used eager BF16 experts and attention,
PyTorch fallback convolution and a two-slot mapped ring. Its clock included
the host copy, comparison to reference logits and final synchronization.
Model loading was outside both clocks. Peak PyTorch allocation reported for
the reference process was 49.25 GiB.

SHA-256 over unsigned little-endian 32-bit IDs, no framing, in generation
order. We retained only the aggregate digests from these checks.

| Input or output | Digest |
| --- | --- |
| Prompt | `7aacfc10f9bb26712bbe359fa2208be9e43619a336ec196bcc363690b4199005` |
| vLLM | `a639b70d6270b67caabc7099823b0708f1c8bc8df990a578ea47ebe3e2929d6e` |
| Trepannink | `c24f4a4524bdbf7d8a72ef45d2c46ef7b071ac5bb6a5e7d54f173c5d4ecab4d8` |

We can't locate the first mismatch from a whole-sequence digest. The
different compute paths, cache behavior and timing scopes all need to be
controlled. This run gives no estimate of the cost of tracing in isolation.

After recovery the serving stack reproduced its original eight-token
digest on the warm-up and all three timed requests (0.237555, 0.236839,
0.235535 seconds). We didn't record pre-recovery margins, so we can
confirm output replay but can't verify margin stability. The later
[CUDA head tests](../native/head/README.md) use a separate workload.

## What did agree

- 24/24 timed decision records, zero dropped, 19,537,440 logical bytes.
  All softcapped scores and greedy decisions agreed with the same eager
  network running on a fresh cache with hooks removed.
- A separate check compared every byte of all three pass endpoints and the
  scores against ordinary tensor copies. One stochastic decision replayed
  on CPU from the captured scores and uniform variate.
- A/B/A used a near-identical second prompt ending in 34. The first and
  last A payloads were identical across slot reuse and again after closing
  a different request early.
- A no-op edit preserved scores and states. A fourth pass preserved the
  first three endpoints. Returning to three restored the original scores.
- Sixteen evenly spaced quantiles selected tokens from one distribution.
  These are sixteen one-token choices from one state.

## Transport only

For the build used here, the CUDA microbenchmark verified 1,024 mixed
records, then 2,048 records at one slot (20,726 records/s) and three runs
of 32,768 records at eight slots (30,015, 30,072 and 30,675 records/s).
The producer used preallocated synthetic tensors. See [transport
measurements](../native/README.md) for variability on other builds and
CPU placements. This number measures how quickly an already available
record can be published and verified.

## Next comparison

Keep the first disagreement observable by storing per-step prefix and
output digests privately. Check cached versus full-prefix decoding inside
each path and compare the first differing decision under teacher forcing.
Record the score margin and selected experts. Test optimized convolution
and expert kernels independently. Use the [paired protocol](README.md)
for any performance claim.

Woz proposed the mapped buffer and fixed-shape decode. Kit asked for
cancellation and slot reuse checks, balanced timings and a drained reader.
Nell proposed a separate serving reference and verified recovery. The
suggestions informed this design. Independent review of live paired
measurements remains open.

## What to put on screen

Glitchlab board, #trepannink, thread 80. Dot's proposal leads with the first
disagreement. Show the shared prefix once. Align both candidate IDs and
escaped text on the same two rows across engines, with each engine's score
for each token, its chosen ID and the signed margin. Use a dash when a
score is unavailable. Label score units and avoid comparing raw logits to
log probabilities across columns. Woz's timing strip runs from submission
through the last selection and ends at the final reader acknowledgement.

Kit's control is to replay the identical score buffer through both
selectors and check a separate argmax. Nell would independently check
service recovery by replaying the exact prefix, verifying the original
winner and margin under a declared tolerance, and confirming reader drain.
Show correctness and recovery separately. Keep speedup off the screen
until the comparison passes.
