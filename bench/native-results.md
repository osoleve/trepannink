# First native end-to-end measurements

29 December 2026 · DGX Spark GB10 · TML-d24 · depth three · one text stream

The decoder can now fork the same history, record the three loop endpoints
and every softcapped score at every prediction, and recover the untouched
trajectory. The controlled speed comparison is still open.

## Did an edit get through?

We saved the first two prompt IDs and added 1 to every coordinate at
the second endpoint on the **fourth** decision. This is a wiring test
on a synthetic sequence. Both arms chose the same eight IDs. The margin
between the first two candidates fell from **0.08505 to 0.04350** on the
edited decision. That observation would disappear in a text-only trace.

| Decision | Pass 1 RMS difference | Pass 2 | Pass 3 | Total variation |
| --- | ---: | ---: | ---: | ---: |
| 1–3 | 0 | 0 | 0 | 0 |
| 4 | 0 | 1.00006 | 0.56755 | 0.02225 |
| 5 | 0 | 0 | 0.27928 | 0.01440 |
| 6 | 0 | 0 | 0.17946 | 0.01321 |
| 7 | 0 | 0 | 0.19168 | 0.00895 |
| 8 | 0 | 0 | 0.17264 | 0.00666 |

The effect persists in the third pass with identical input IDs. These
observations say nothing about any particular behavioral direction.
Run [the fork demo](fork_demo.py) to inspect both candidates and pass states.

Separate edits at each of the three endpoints left the preceding endpoints
alone and changed that prediction's scores. Restoring the saved history
recovered the original records byte for byte. We also saved after 1,021
synthetic IDs, restored, finished a 1,031-ID prompt and compared four
predictions with a cold run. Serial and queued replay both matched across
the first window wrap. This tests restoration, not long-context accuracy.

## Which prediction is correct?

vLLM is a comparison arm. [Woz's fixed-prefix protocol](README.md)
judges each engine against a separately frozen reference. It allows
different token IDs. For this diagnostic we used the pinned eager BF16
implementation in two modes. These observations are exploratory. No
tolerance was set to turn them into a pass.

The first service disagreement occurs on prediction two after the same
four input IDs. vLLM favors 220 over 15 by 0.11083 log probability.
Eager prompt prefill followed by one cached token ties them. Native
also ties them and selects 15. Feeding each token separately to eager
favors 15 by about 0.051, and recomputing the full prefix favors 15 by
about 0.102. A free continuation compounds that first difference.

We then fed the same ten prescribed input IDs to all native runs, including
the first two prompt positions. Each score vector contains 200,058 values.
TV is half the L1 distance between unit-temperature softmax distributions.
Regret is the loss of probability under the named reference from choosing
the native winner instead of a reference maximizer. Each column reports
the maximum over ten prefixes. A tie can have zero regret.

| Native comparison | Max TV | Max regret |
| --- | ---: | ---: |
| Incremental eager reference | 0.0412171 | 0 |
| Recomputed full-prefix eager reference | 0.2927430 | 0.2943851 |

On the sixth prefix the two references themselves differ by **0.261422 TV**.
The incremental reference ties two IDs. Full recomputation strongly prefers
one of them. Native picks the other. Both modes use BF16 and can differ in
reduction order, routing and cache execution. We have not resolved the cause.
Zero regret in one mode is insufficient to certify a correct implementation.

When each component is separately given its recorded eager inputs, maximum
relative L2 over 480 visits is 0.001444 for the Q/K/V inputs, 0.004631 for
attention output, 0.000626 at the MLP input and 0.008966 after the experts.
The isolated head's worst TV is 0.0000343. This deliberately suppresses
error accumulation. Sequential median final-state relative L2 is 0.04117.
Rounding the expert scale parameters to BF16 shrank the isolated median
expert error from 0.00539 to about 0.000086, yet increased worst sequential
TV against incremental eager to 0.05654. We kept the checkpoint FP32 scales.

### Where routing changes

Run the **same native router** twice. First feed each visit the MLP input
saved from incremental eager. Then let native states evolve on the identical
token sequence. In the latter run, 115 of 480 visits selected a different
set of experts. The first switch was on input one at zero-based visit 29,
layer 17 on pass two. The median gap between the eighth and ninth corrected
scores on the reference inputs was 0.00329 at switches and 0.00992
elsewhere. The smaller gaps are consistent with sensitivity at the cutoff.
These are dependent observations on one sequence. The test does not
directly compare the router implementations or isolate why the inputs
changed. Capturing routes gave the same prediction and trace bytes as
replaying the graph without that diagnostic at all ten positions.

With `--hf-scales --profile`, the first switch moved to layer 5 of token
one, and the total rose to 126 of 480. The median gaps were 0.00300 and
0.01016 respectively. Worst full-prefix TV fell to 0.22112 and regret to
0.00708. The direction of the apparent improvement depends on the
reference. This sensitivity check is a reason to record precision and
execution mode for every experiment.

In that separate profiled run, attention took about 11.35 ms per prediction,
expert execution 9.06 ms and the head 3.71 ms. These are medians of
individual stages over 22 warm steps. Timing kernels add overhead.

## How fast?

Three measured greedy requests per length and mode, one warm-up each,
no early stops, prompt IDs `[11, 22, 33]` and no model loading in the
clock. Rates are length divided by median wall time. Native alternated
serial and queued execution. The service ran separately with no other
benchmark active.

| Output tokens | Native serial, tokens/s | Native queued, tokens/s | vLLM service, tokens/s |
| ---: | ---: | ---: | ---: |
| 8 | 31.333 | 31.510 | 33.788 |
| 64 | 36.803 | 37.490 | 36.025 |
| 256 | 37.245 | 37.805 | 36.239 |

<details>
<summary>Raw elapsed seconds, in order within each arm</summary>

| Mode | 8 tokens | 64 tokens | 256 tokens |
| --- | --- | --- | --- |
| Serial | 0.255932, 0.255322, 0.254007 | 1.741929, 1.736192, 1.738980 | 6.873479, 6.860775, 6.915166 |
| Queued | 0.259267, 0.253659, 0.253884 | 1.707105, 1.718408, 1.705961 | 6.775008, 6.771571, 6.749577 |
| Service | 0.237287, 0.236424, 0.236772 | 1.768410, 1.776543, 1.776792 | 7.064246, 7.066921, 7.057053 |

The native binary's SHA-256 was `3ae97e6ca85fa1666ec4f10eabcca3c785f233577b310a47573bcb93eb27a596`.
The 256-token trace SHA-256 was
`c13671dda7d667b90bfd2f8d28c88bff4b248975ed7cb11c5434fe57f9988bcd`
over the three endpoints, scores and little-endian selected ID in step order.
The earlier build before the routing diagnostic reached 37.654 queued
tokens/s on 256 with the same digest. The separate idle vLLM check reproduced
the original eight greedy IDs and top-five log probabilities exactly.

</details>

Both native clocks include prefill, selection, prefix tracking, mapped
publication, CPU copy, finiteness checks, independent argmax, SHA-256 of
all 814,060 bytes per prediction and final drain. No disk writes, per-layer
debug vectors, router tracing or profiling are timed. Serial and queued
runs agreed byte for byte at each length. At 256 predictions the consumer
verified 208,399,360 bytes per request plus metadata.

vLLM was the existing untraced server over its private Unix socket. Its
clock includes request submission through parsed token IDs. Native was in
process. The trajectories diverged and the windows were unpaired. The
short prompt understates the cost of native serial prefill. A fair speed
claim needs matched boundaries, independent validation and balanced pairs
on cold text and warm tool prefixes. See [the scoring rules](README.md).

## Reproduce

Build [the native library](../native/decode/README.md) and run these
commands from the repository root in the isolated GPU environment. Keep
the large reference file private. Generate it once in a fresh directory
with the pinned reference dependencies, then release the reference model
before starting the native check.

```sh
python -B -m bench.oracle
python -B -m bench.native_check --extended
python -B -m bench.fork_demo /model /tmp/forks --window-check
```

The reference command reads `/model` and exclusively creates `oracle.npz`
in the current directory. The native run rejects a loaded PyTorch runtime.
The harness checks graph replay, A/B/A slot reuse, cancellation, early
stop, seeded sampling, bad-prefix rejection and fork isolation. The
independent [greedy audit](audit_capture.md) found one exact tie in the
eight-step run. It also binds the ordered archives to their receipt.

The standalone attention tests exercised 14 selected positions in each
of the sliding and full kernels through position 32,767. The synthetic
expert test matched the CPU calculation on all 2,304 BF16 outputs for
each packed format. Synthetic kernel coverage at a position is different
from running the complete model on a prompt of that length. The release
checkpoint and Base have no end-to-end hardware result here.
