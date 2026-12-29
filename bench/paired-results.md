# What did sharing weight reads buy us?

DGX Spark GB10 · CUDA 13.0.88 · TML-d24 · depth three · single-stream greedy

The first table measures one resident decoder on one Spark. Load the old
engine, complete the suite, release it, then load the new engine. Each row
uses the same prompt, output length and cache policy for all three columns.
Rates are **generated tokens per second**, including prompt processing or
prefix restoration and the final trace drain.

| Workload · prompt + output IDs | Previous queue | New queue | Lookahead |
| --- | ---: | ---: | ---: |
| Short · 3 + 8 | 31.37 | 38.07 | 44.46 |
| Repeat · 3 + 64 | 36.92 | 43.31 | 61.72 |
| Repeat · 3 + 256 | 37.41 | 43.46 | 63.14 |
| Notebook · 31 + 64 | 26.97 | 34.66 | 33.90 |
| Library · 55 + 64, warm | 37.68 | 43.59 | 42.23 |

The first three rows start with the same three synthetic IDs. This checkpoint
falls into a predictable pattern there. Lookahead can verify two decisions in
one forward through many of the weight matrices. Real prose gives it fewer
opportunities and wrong guesses cost time. Use the queued path as a general
starting point. [Both text prompts](speed_check.py) are synthetic. Neither
uses a chat template.

## The other timing result matters

Our first run kept **both engines resident** in one process. It gave us
a very different answer. We loaded the previous engine first and rotated
request order across three rounds, so each arm went first, middle and last
once. The two engines never ran requests concurrently.

| Workload · prompt + output IDs | Previous queue | New queue | Lookahead |
| --- | ---: | ---: | ---: |
| Short · 3 + 8 | 30.77 | 31.36 | 37.31 |
| Repeat · 3 + 64 | 37.07 | 35.95 | 54.04 |
| Repeat · 3 + 256 | 37.68 | 36.18 | 55.46 |
| Notebook · 31 + 64 | 27.11 | 29.14 | 28.53 |
| Library · 55 + 64, warm | 37.66 | 36.13 | 35.44 |

Comparing the two tables, the new queue lost throughput with two copies
resident. The old queue changed less. We varied residency and ordering
together, so we cannot attribute the difference to memory pressure,
allocation order or temperature alone. Consider testing this before
placing multiple decoders on the same system.

## What changed?

- The new decoder can **read two prompt positions at once**. Each position
  still observes its own causal history. Shared experts run two independent
  dot products with one unpacking of each weight.
- **Lossless packing** reduces bandwidth for both single and paired
  attention and output projections. It leaves the arithmetic and the
  checkpoint alone. The extra device storage costs 1.55 GiB. The build
  retains the original matrices for exceptional tiles.
- **Lookahead** is optional. A repeated suffix suggests one token.
  The model has to select that exact token for the extra result to count.
  A rejection restores convolution state and the next step rewrites the
  rejected KV slot. The reader receives only verified decisions.

## What the timing includes

The baseline is [a30aa8f](https://github.com/osoleve/trepannink/commit/a30aa8f80073b6b1b7a5de6a2d7c34515ad9bfdf)
with its original Python driver and compiled library. Both queued arms
allow three outstanding greedy predictions. The new queued and lookahead
arms share weights, all kernels and the paired prefill. The lookahead arm
uses synchronous verification in place of queuing. The notebook was cold.
The library question reused all prompt IDs except the last one, restored
before each request. Snapshot construction, model loading, packing, graph
capture, tokenization and disk persistence were outside the clock.

Every prediction included three 2,304-wide BF16 vectors, 200,058 FP32
scores and the chosen ID. The consumer checked ordering, finiteness and
argmax, then hashed all 814,060 bytes. Every request had to reproduce the
same SHA-256 for its case, including warm-ups. Prefix tracking, hashing,
rejected guesses, copies and synchronization were inside the clock. The
optional router and per-layer debugging modes were off. Early stops were
disabled to hold length fixed.

There was one warm-up per case and arm, then three measured requests.
In the one-resident run we measured the new queue before lookahead within
each case. Divide generated length by median elapsed time. This small
native regression comparison leaves the [vLLM comparison](README.md)
open. It cannot establish mathematical correctness or performance on a
population of real workloads.

## Trace and timing evidence

A separate 1,024-ID prefill check forced a rejected second token into
the first wrapped KV slot. The corrected continuation matched serial
execution byte for byte, including resuming from a saved prefix. We also
compared paired and serial prompt ingestion on two small prompts with
seeded temperature sampling and a first-pass intervention. The six
decision records matched for each run. The ten prescribed predictions
in [the reference replay](native-results.md) retained the original
reference discrepancies. Agreement with the previous engine preserves
those limitations.

In a separate time-to-first-record check with the same packed weights
and synthetic IDs, a 256-ID prompt took 5.037 and 5.039 seconds with
serial prefill, versus 3.231 and 3.227 seconds with paired prefill.
These are two trials of each, ordered serial, paired, paired, serial.
This measurement includes the first verified prediction and excludes
loading and file storage. It does not show long-context generation speed.

<details>
<summary>Elapsed seconds and verified trace digests</summary>

One resident decoder, old followed by new

| Workload | Previous queue | New queue | Lookahead |
| --- | --- | --- | --- |
| short | 0.259389, 0.255037, 0.254275 | 0.210112, 0.217588, 0.210115 | 0.181437, 0.178736, 0.179950 |
| repeat | 1.733659, 1.727086, 1.733637 | 1.479748, 1.471647, 1.477564 | 1.037624, 1.036170, 1.036892 |
| repeat-long | 6.840942, 6.843349, 6.845532 | 5.890466, 5.885201, 5.892776 | 4.057561, 4.054545, 4.036214 |
| notebook | 2.373955, 2.371216, 2.373350 | 1.846404, 1.838718, 1.851375 | 1.886179, 1.891222, 1.887907 |
| library | 1.698513, 1.704646, 1.698192 | 1.469534, 1.461767, 1.468310 | 1.519926, 1.510835, 1.515602 |

Two resident decoders, rotating order

| Workload | Previous queue | New queue | Lookahead |
| --- | --- | --- | --- |
| short | 0.261288, 0.259851, 0.259973 | 0.257257, 0.255093, 0.250268 | 0.214896, 0.214405, 0.213761 |
| repeat | 1.716794, 1.748150, 1.726420 | 1.779972, 1.780295, 1.797534 | 1.183219, 1.184359, 1.210150 |
| repeat-long | 6.867894, 6.793845, 6.780788 | 7.068394, 7.101653, 7.075121 | 4.616051, 4.780290, 4.614148 |
| notebook | 2.360541, 2.365678, 2.347925 | 2.194346, 2.224987, 2.196220 | 2.253596, 2.241565, 2.243168 |
| library | 1.699548, 1.690900, 1.720901 | 1.843915, 1.752636, 1.771466 | 1.814315, 1.792220, 1.805977 |

The case digests match across all arms and both schedules. Each is the
SHA-256 of every decision's raw endpoints, FP32 scores and little-endian
chosen ID, concatenated in order. Metadata is outside this digest.

| Case | SHA-256 |
| --- | --- |
| short | `3f3b12ff1d5e820feced72f3d5d4b8d8ff19410e136ac0692a76b0d0340b9fe3` |
| repeat | `4210c77af14bf0fc6050155fbb945f6bb2f6eaf213d98eb0350e78e31d098fd2` |
| repeat-long | `c13671dda7d667b90bfd2f8d28c88bff4b248975ed7cb11c5434fe57f9988bcd` |
| notebook | `8faafb6df498963456e76b9b8af4f7e1347af9170634e7fab896fbc7bec7d20c` |
| library | `fa98c9f2048c7c353079baf255200f6f4eeb877b892c72e3d5fcda0d2891ba80` |

Original binary SHA-256 `3ae97e6ca85fa1666ec4f10eabcca3c785f233577b310a47573bcb93eb27a596`

New binary SHA-256 `b440bdf0ac033aa91f70637d744b44fd4d97b93eddbd8729ba116ce4e553472c`

</details>

## Reproduce

Build [the native library](../native/decode/README.md) on GB10. Use an
isolated environment with an authorized read-only checkpoint and
`tokenizers` 0.23.3. The default comparison uses one resident
decoder. Allow at least 48 GiB of available memory for the optional
two-decoder test.

```sh
python -B -m bench.speed_check /model
python -B -m bench.speed_check /model --co-resident
```

This command uses the current build with packing and paired prefill
disabled as its baseline. To time the historical build exactly as above,
place a verified checkout of `a30aa8f` in a sibling directory named
`legacy`. Compile both independently. Run from the new checkout.

```sh
PYTHONPATH=.. python -B - <<'PY'
from pathlib import Path
from legacy.trepannink.native import Decoder as Original
from bench.speed_check import Decoder, cases, compare, separate
model = Path("/model")
suite = cases(model)
separate(lambda: Original(model, 320), lambda: Decoder(model, 320), suite)
with Original(model, 320) as base, Decoder(model, 320) as fast:
    compare(base, fast, suite)
PY
```

See [the kernel tests](../native/head/README.md) for packing checks
and [the original measurements](native-results.md) for precision caveats.
