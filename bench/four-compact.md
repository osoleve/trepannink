# How many times do we pay for the same weight?

Inkling 2 Mini visits its middle twelve layers three times. On four
Last Note streams, **1.68 GB of expert weights per step** belonged to
experts that had already run earlier in that step. The catch is how long
we have to hold on to them.

**47.39 ms on fixed replay, 44.74 ms on live tools.** We saved 0.67
and 0.71 ms per four-token step respectively, with identical outputs
and observations. Both still exceed 43.75 ms. [See the results](#what-happened-on-the-last-note).

## Eleven layers stand between reads

We saved the top eight expert IDs for each of four tokens at all 48
layer visits, every eighth step of [four real continuations](four-forks.md).
The [route analysis](roof/four_compact.py) counts an expert once per
visit even when several lanes pick it. Each physical layer owns a
different bank of 128 experts.

Across [40 sampled steps](results/four-compact-heads.json), the 36
middle visits averaged 859.125 such selections per step. Only 484.675
distinct layer and expert pairs were involved. A pair costs 4,478,976
bytes for the NVFP4 projections and their original scale arrays.
Multiplying the difference by that cost gives the 1.68 GB. This is a
count of logical reads before compression or hardware caching.

Between consecutive visits to a layer we found at least 0.779 GB
of **other expert weights**, averaging 1.152 GB. Attention and the
KV cache add more traffic. The next visit needs the previous pass's
output, so we can't put all three passes through one matrix multiply.

Our Spark reported 24 MiB of L2 and a maximum persisting allocation of
18 MiB. Even if all 18 MiB survived each pass boundary and all of it
was useful, it would cover 36 MiB of first reads on passes two and
three combined. That's about 0.16 ms at the [streaming read rate](roofline.md).
This bound counts each selected weight once within a pass.

We tried protecting part of the packed input projection for layer 6,
which is used on every pass. We set the access policy window on CUDA
graph kernel nodes and requested a matching L2 reservation. After four
warmups we measured 80 steps, first increasing the window from 1 to
8 MiB, then decreasing it. We ran the default before and after each
sweep. The [GPU intervals](results/four-compact-pilot.json) averaged
45.11 ms by default and 45.08–45.12 ms with a reservation. We left
that setting alone. These short trials tell us little about differences
of a few hundredths of a millisecond.

## Make the repeated reads smaller

The [expert kernel](../native/decode/moe.cu) uses one E4M3 scale byte
per 16 weights on the first 20 physical layers. These account for 44
of 48 visits. We take the minimum of each group of 16 scale bytes and
store four bits per offset. Eight bytes of offsets plus one minimum
replace 16 read bytes. An offset greater than 15 selects the original
scale array for that group. The same packed array serves all visits to
a layer. Router choices, weight codes and arithmetic stay the same.

The [first layout test](results/four-compact-layouts.jsonl) is a good
reason to time the result too. Keeping the minima in a separate array
and putting them next to their offsets both saved about 215 MB of read
misses per step. The separate array **slowed** expert execution from
25.00 to 25.23 ms. Interleaving brought it to 24.57 ms. Those are
medians of four trials per layout on the same saved activations.

With the final code we alternated the build order across
[six pairs](results/four-compact-experts.jsonl). Each trial replays
all 48 visits in order for all 40 sampled steps. We replayed the
saved BF16 inputs through routing, both expert projections, activation
and combination, then compared every output with the original bytes.
Median expert time fell from **24.98 to 24.70 ms**. Packing won all
six pairs, including the slow first baseline trial. Median L2 read
misses dropped from 5.657 to 5.441 GB per step. The observed reduction
of **216 MB** is several times the 36 MiB between-pass cache estimate.

## Exact KV compression

Each head has 128 BF16 values. A warp checks whether their exponents
fit within a span of 15. If they do, the sign, seven fraction bits and
four bits of exponent offset fit into 12 bits. The [encoder](../native/decode/keys.cuh)
tucks the fourth word into the spare bits of the first three. A byte
per head holds the shared minimum or selects a raw fallback. A packed
head needs 192 bytes plus its tag. The decoder recovers the original
BF16 bits before computing a dot product.

We inspected [1,991,488 heads per plane](results/four-compact-heads.json)
after prefilling the four prompts. **98.88% of keys** and **98.29% of
values** fit. Including the tag and raw fallback, this would reduce
the bytes requested for keys by 24.33%. Allocation stays fixed at the
worst case. On the [previous estimate](four-attention.md#is-720-ms-available-in-attention-alone)
of 520 MB of keys per step this works out to roughly 127 MB.

Could we just reuse the same KV across passes? We compared the 128
BF16 words at the same physical layer, input position and head between
passes one and two and again between two and three. **Zero of 995,744
key pairs and zero of 995,744 value pairs were identical.** Sharing
the weights doesn't make the cached states interchangeable.

Keys already serve three query heads together. Values normally get
read by three separate blocks. In our [short trials](results/four-compact-pilot.json)
on the same 48 steps, the two BF16 controls took 14.40 and 14.46 ms in
attention. Packing keys took 14.02 ms. Packing both and sharing the
value unpack across three heads took 14.07–14.10 ms with two unroll
settings. We chose the simpler **keys only** implementation. The small
difference between the two optimized versions merits a longer test
before drawing conclusions about other context lengths.

The cache keeps full-size slots for escapes. The tags fit in unused
space before the KV history. Going from prefill to decode converts
each active lane's live keys once. Returning to prefill or a prefix
snapshot restores ordinary BF16. The [decoder](../native/decode/decoder.cu)
tracks each lane independently. Both checkpoint banks retain BF16. We removed the unused
space for eight full-attention rings in each snapshot. This saves
32 MiB per bank and lane, 256 MiB when all eight snapshots are present.

### Getting the memory back

The scale table takes **683.44 MiB**. Our first implementation allocated
that as a new buffer. Two fixed replays received SIGTERM after 107
requests each. We subsequently traced both signals to the host's memory
watchdog. It logged 2,011 and 2,012 MiB available, just below its
2,048 MiB threshold. The reference server was still resident on the
same unified memory system. We excluded both incomplete attempts.
The first live run took 44.90 ms per full
step. We repeated it on the revised build for the comparison here.

The [packed vocabulary projection](../native/head/inkhead.cu) had a
full BF16 matrix alongside its packed copy, just in case any tile
needed to fall back. Entering four-lane mode is a one-way transition.
After that point only the exception tiles need the original data.
We copy them into a temporary buffer, record each index inside its
unused packed tile and move the exceptions to the end of the original
allocation. The scale table now fits in the front.
The [device probe](results/four-compact-heads.json) found
only 25,592 escapes among 1,800,522 tiles. That's 12.50 MiB of
exceptions and 683.44 MiB of scales in an existing 883.41 MiB buffer.
The final runs completed with no driver allocation warnings.

If the head is unpacked or there are too many exceptions, the code
keeps the raw head and uses a separate scale allocation. An early
size check rejected the release checkpoint before measurement. It
stores 201,024 rows for 200,058 scored tokens. The corrected check
allows the padding. The mode is opt-in for four lanes, row-major NVFP4
experts and capacity through 16,384 tokens.

## What happened on The Last Note?

The time we wanted to beat was 43.75 ms per decode step with four
active streams. The clock includes the transfer and checks for all
four observations. Prompt processing, sampling, writes and the tail
with fewer active lanes also affect end-to-end throughput.

| Workload | Four active | Wall time | Generated tokens/s |
|---|---:|---:|---:|
| [Fixed, previous](results/four-attention.jsonl) | 48.06 ms | 460.54 s | 68.01 |
| [Fixed, compact](results/four-compact.jsonl) | **47.39 ms** | **455.47 s** | **68.77** |
| [Live, previous](results/four-attention-live.jsonl) | 45.45 ms | 179.98 s | 62.02 |
| [Live, compact](results/four-compact-live.jsonl) | **44.74 ms** | **177.49 s** | **62.89** |

The [fixed replay](four.md#replaying-the-same-156-model-calls)
took **5.07 seconds less**. We replayed the same prompts, seeds and
lengths across 12 rollouts. All [156 output and trace hashes](results/four-compact-comparison.json)
matched and both runs reused 315,896 prompt tokens. There were 6,855
[full steps](results/four-compact-timing.json), down from 6,894. Requests
finish at slightly different times, which changes the batch mix.
132 of 156 calls finished faster. Those requests share one GPU and
one scheduling run, so their durations are correlated.

The earlier [uninstrumented vLLM baseline](results/four-vllm.jsonl)
took 436.46 seconds on the same Spark. That leaves 19.01 seconds to
recover. With all other costs held fixed, breaking even would take
44.62 ms per four-token step. The original 43.75 ms goal is stricter.
The runs here used Inkling 2 Mini release at depth three, an FP32 head,
four concurrent clients, both prefix checkpoints and direct trace
writes. We kept the existing vLLM service resident.

The [live timing log](results/four-compact-live-timing.json) contains
1,678 full steps, compared with 1,684 previously. The live run saved
2.50 seconds. Its last agent spent 40.91 seconds on its own.

The four live agents produced 11,162 tokens over 69 requests and
called 65 simulated tools. All 16 branches ended in replies. The
[live cohort digest](results/four-compact-live-comparison.json) matched
the previous run across prompts, seeds, sampled IDs, cache boundaries
and trace hashes. The earlier live vLLM run chose different tools and
response lengths. Use the fixed workload for the speed comparison.

Both audits read the binary traces back from disk and resampled every
token with the original CUDA sampler. The [fixed](results/four-compact-audit.json)
and [live](results/four-compact-live-audit.json) audits covered 42,484
records and 34,584,525,040 bytes. This checks capture integrity and
sampler consistency. The two builds used the same observation contract.

## Did the reads disappear?

We counted 32 bytes per L2 read miss and write sector using CUPTI.
The [production probe](results/four-compact-decode.json) used the
same four streams and three 100-step windows as the
[previous probe](results/four-attention-decode.json). It checked
all 1,280 payloads against their serial hashes. The windows include
concurrent direct writes. The lane clock includes payload transfer
and checks and excludes sampling and the trace reader.

| Per four-token step | Previous | Compact |
|---|---:|---:|
| L2 read misses | 9.573 GB | 9.229 GB |
| L2 writes | 0.677 GB | 0.683 GB |
| Time inside the lane call | 47.16 ms | 46.90 ms |

We cut **344 MB of read misses** per step. The reduction is close to
what we'd expect from about 216 MB of expert scales and 127 MB of key
reads. That's a consistency check across separate measurements. These
counters don't identify which tensors missed, and a write sector may
stay in L2. The GPU counters also exclude the CPU and disk.

Between the two builds, the fixed replay gained 0.67 ms and these
four probe streams gained 0.26 ms. Unpacking, less regular accesses
and different mixes of sequence lengths can all affect the return
on each byte saved. We ran each complete workload once per build.
Small timing differences may reflect scheduling and clock variation.

At the new traffic level, 43.75 ms would require **226.55 GB/s** of
combined counted reads and writes. Our streaming read calibration was
235.96 GB/s and the copy calibration reached 220.4 GB/s counting both
directions. The next question is how to reduce more of the compulsory
traffic without adding a dependent lookup to the common path.

## Check the numbers

Run `python -m bench.roof.compact_report` from the repository root to
validate the public aggregates. The CUDA tests exercise every BF16
bit pattern in each word position, signed zeros, wide exponent ranges,
scale escapes and both matrix strides. The lane tests also check sparse
masks, a wrapped sliding window, continued prefill and branching between
checkpoints after decode.

For a new GPU run follow [the original setup](four.md#check-the-numbers)
with the private fixture, release model and simulator. Use a fresh
directory for `WORK`, absolute paths for `WORK`, `MODEL` and `PLAN`,
and the same CUDA 13 environment on the Spark. Allow space for the
34.58 GB of traces. The production Python API switch is
`Decoder(..., compact_decode=True)` with `Lanes(decoder, 4)`.

```sh
umask 077
ROOT=$PWD
export OPENBLAS_NUM_THREADS=1
make -C native/decode -j4
make -C bench/roof four-compact build/counters build/check_keys build/check_scales
bench/roof/build/check_keys
bench/roof/build/check_scales
python -m bench.live_last_note "$PLAN" "$WORK/live" --candidate "$MODEL" --direct-trace --compact-decode
python -m bench.last_note "$WORK/fixture.json" "$WORK/fixed.jsonl" --candidate "$MODEL" --direct-trace --compact-decode
python -m bench.report_four "$WORK/fixed.jsonl" --fixture "$WORK/fixture.json"
python -m bench.report_four "$WORK/live"
python -m bench.roof.four_capture "$MODEL" "$WORK/fixture.json" "$WORK/sample.npz"
cd bench/roof/build
PYTHONPATH="$ROOT" python "$ROOT/bench/roof/four_decode.py" "$MODEL" "$WORK/fixture.json" "$WORK/whole" \
  --direct-trace --compact-decode --counters user
PYTHONPATH="$PWD/four" python "$ROOT/bench/roof/four_replay.py" "$MODEL" "$WORK/sample.npz" \
  ./four_project.so ./four_scales.so --rounds 1 --repeat 6 --counters user
PYTHONPATH="$PWD/four:$ROOT" python "$ROOT/bench/roof/four_compact.py" "$MODEL" "$WORK/fixture.json" "$WORK/sample.npz"
```

Our driver restricted CUPTI to administrators. We used the existing
`--counters sudo` option for the local counter observer. The model,
HTTP replay and trace readers ran as the ordinary user. Only run
trusted local builds. The diagnostic decoder can read private tensors.
