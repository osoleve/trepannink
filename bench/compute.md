# Long prompt prefill on a DGX Spark

**Trepannink returned the first token sooner in 47 of 48 pairs** on the
two prompts we used for tuning. All 48 first IDs agreed with vLLM.
Trepannink read and recorded all three loop endpoints and all 200,058
logits before sending the ID. vLLM ran without these captures.

| Cold input → 1 ID | Trepannink median | vLLM median | Lower latency | Trepannink first |
|---|---:|---:|---:|---:|
| 1,024 | 274.62 ms | 307.62 ms | 10.7% | 23/24 |
| 2,048 | 511.31 ms | 645.14 ms | 20.7% | 24/24 |

The earlier BF16 build [lost all twelve long pairs](roofline.md#how-much-survives-a-real-request).
The new path uses the same release checkpoint, with block-scaled NVFP4
activations in wide NVFP4 expert products. **This changes the math.**
The scalar option remains the reference for replay.

## What exactly did we time?

Both servers stayed resident on the same GB10. The [client](matched.py)
starts the clock before opening the loopback HTTP connection and stops
at the first parsed token ID. The test uses the fixed-length completion
endpoint. Chat templating, model loading, tokenizer work on the input,
and final stream closure are outside this timing boundary. The
[reader](token_stream.py) writes a binary row and a JSON observation
before emitting the first token. Final close and durability are separate.

* Inkling 2 Mini release, three passes, one request at a time, greedy,
  FP32 output projection on Trepannink. The installed vLLM ran eager with
  prefix caching, four sequence slots and a 65,536-token context limit.
  The Trepannink fixture allocates 2,049 positions. The comparison is
  specific to those configurations.
* [The prompts](prefill.py) are a fixed pattern of diverse token IDs.
  The shorter prompt is a prefix of the longer one. Each pair used the
  same input IDs with a fresh cache salt per request. The client checked
  the vLLM input and cache counters and the candidate's receipt for zero
  hits. Each arm got a warm-up per length to populate its graphs and code.
* The [sweep](cold_sweep.py) shuffled length order and reversed server
  order on alternate trials. The 1,024-token median paired saving was
  32.81 ms when vLLM went first and 34.21 ms when Trepannink went first.
  The 2,048-token savings were 132.88 and 133.79 ms respectively. One
  1,024-token request took 460.09 ms on Trepannink. All trials are included.
* See the [48 paired observations](results/compute-long.jsonl) and
  [independent reread](results/compute-audit.json). We verified 39,074,880
  bytes of payloads plus chosen IDs, checked finiteness and greedy argmax,
  and reconstructed the observation summaries. There was one distinct
  trace digest per length. Repeated measurements on two fixed inputs tell
  us about timing variability. They do not give 48 independent examples
  of model behavior.

Grouping consecutive pairs at each length gives 12 blocks with both
server orders. The [scorer](score.py) gives median ratios of vLLM time
to Trepannink time of 1.122 and 1.261. Its one-sided 95% lower bounds
are 1.118 and 1.255 under the assumption of independent timing blocks.
Thermal or clock changes could correlate successive blocks.

## Did the win transfer to new text?

We froze the binary and generated [six synthetic field notebooks](cold_sweep.py)
after tuning. Each uses the same template with different sightings, times,
weather and counts. We took the first 1,024 and 2,048 tokens of each and
timed two pairs per input, reversing server order on the second trial.

| Cold input → 1 ID | Trepannink median | vLLM median | Lower latency | Trepannink first |
|---|---:|---:|---:|---:|
| 1,024 | 309.26 ms | 355.48 ms | 13.0% | 11/12 |
| 2,048 | 530.23 ms | 703.04 ms | 24.6% | 12/12 |

The [24 pairs](results/compute-notes.jsonl) cover eight distinct first IDs.
Both servers agreed every time. The [audit](results/compute-notes-audit.json)
verified another 19,537,440 bytes of observations and IDs. The one loss
was by 0.94 ms on the first 1,024-token notebook. This extends the result
to a second family of inputs. Concurrent chat sessions remain untested here.

## Short prompts and continuations

The [matched continuation check](results/compute-pairs.jsonl) used the
same build with the two fast options on. The table gives median first-ID
latency and median time through the final response and reader drain.

| Fixture | First ID, Trepannink / vLLM | Whole request, Trepannink / vLLM | Whole request wins |
|---|---:|---:|---:|
| 14 cold → 48 count IDs | 63.66 / 74.34 ms | 1,239.60 / 1,313.90 ms | 8/8 |
| 128 cached + 6 new → 31 lookup IDs | 58.21 / 70.80 ms | 821.36 / 860.93 ms | 8/8 |

The [reread](results/compute-pairs-audit.json) verified all 632 timed
decisions. First-ID wins were 6/8 and 7/8. Both first-ID medians were
slower than the earlier short-prompt measurements on this machine, as
were vLLM's. These are separate runs. Keep the comparison within each pair.

## Where the time went

The [native timer](results/compute-pp.jsonl) measures prompt processing
alone. It excludes the head and the untimed probe. Medians over nine
trials after warm-up, alternating order, compared with the
[previous nine trials](results/roof-pp.jsonl) on the same inputs are shown below.

| Input | Previous BF16 | New mixed path | New input tokens/s |
|---|---:|---:|---:|
| 1,024 | 440.84 ms | 265.36 ms | 3,859 |
| 2,048 | 848.10 ms | 500.95 ms | 4,088 |

The untimed probe selected ID 220 consistently. The internal state hashes
changed between modes. A slow 965 ms native trial at 2,048 is included.

### How much useful arithmetic did the experts do?

We captured the production CUDA graphs in Nsight Systems after warm-up.
Each length ran six times, alternating order in successive pairs. The
[reducer](compute.py) checks all 48 visits in order. It counts two FLOPs
per multiply-add on eight real routes per input token, excluding padded
rows. That gives `2 × 2304 × (2304 + 1152) × 8 × tokens × 48` operations.

| Tokens | Useful work | Projections | Useful TFLOP/s | All expert kernels | Useful TFLOP/s |
|---|---:|---:|---:|---:|---:|
| 1,024 | 6.26 TFLOP | 114.58 ms | 54.65 | 134.23 ms | 46.65 |
| 2,048 | 12.52 TFLOP | 175.06 ms | 71.54 | 214.43 ms | 58.41 |

The projections include the fused activation. The wider timing adds
routing, selection, scheduling, activation quantization and combining
the results. The numerator stays fixed. These are medians of per-trial
rates and summed GPU kernel durations from the [profile](results/compute-kernels.json).
They exclude inter-kernel gaps. The native and HTTP measurements above
ran without the profiler.

The earlier 44.7 TFLOP/s at 2,048 came from replaying isolated products
with BF16 activations. The measurements here include block-scaled FP4
and BF16 instructions on different routes. Dividing this mixed rate by
the old dense BF16 ceiling would give a misleading utilization number.

### Packing for the consuming warp

The first 20 physical layers account for 44 of the 48 visits. On load we
rearrange their expert weights and scales in place in the private GPU
copy. A tile contains 16 output rows by 64 input channels. A warp can
fetch the tile without jumping a whole matrix row for its next set of
weights. The permutation keeps each row's nibbles and block scales together.
It requires no second copy of the expert matrices. The checkpoint file
stays untouched.

On wide blocks the [SM121 kernel](../native/decode/nvfp4.cuh) quantizes
each activation row with an outer scale of its absolute maximum divided
by 1,536. It tries E4M3 block scales based on 4 and 6 for each group
of 16. The lower absolute reconstruction error wins, with ties going to 6.
This follows the release `hf_quant_config.json` NVFP4 rule and the
installed Inkling vLLM implementation. A warp uses the
[block-scaled MMA instruction](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)
with FP32 accumulation. The first product rounds gate and up to BF16
and fuses the activation. The second consumes a freshly quantized hidden
row per route. The four MXFP8 layers keep BF16 activations. Short prompts
and generation also use BF16 activations with the repacked weights.

The [kernel check](roof/check_scaled.cu) compared 128 activation rows
against a scalar implementation of both scale choices, including zero
blocks. It tested 18,335 output elements across full and partial tiles
with tolerance `0.01 × abs(reference) + 1e-5`. It also checked byte equality
of scalar, grouped and heavily routed short products before and after
the permutation. The release probes had identical digests before and
after changing just the layout.

### The rest of the forward pass

The [residual controllers](../native/decode/residual.cu) reduce to 64
ranks across eight warps. The reverse projections now mix the messages
and normalize in the same kernel. Sliding layers share one retrieved
branch across Q, K and V. Recurrent controllers still receive their
own messages. The [synthetic check](../native/decode/residual_test.cu)
compared Q, K, V and MLP gates against the serial path at one sliding
and one full layer. All eight relative L2 errors were below 0.00015.

Fresh blocks of 256 or more rows stage the whole visit's keys and values.
[Attention](../native/decode/attention.cu) uses batched products across
eight KV heads, processing up to 256 queries at once. It masks future and
expired positions, includes the attention sink, and applies relative bias
only within 1,024 positions. Continuing blocks still read the old ring in
causal tiles. Synthetic tests compared full and sliding attention with
serial CUDA, including output, undo history and published KV slots.

On eligible cold requests the [decoder](../native/decode/decoder.cu)
saves the same 64-token-aligned prefix while running the entire prompt.
For 1,024 tokens that means keeping the snapshot at 960 without running
960 and 64 as separate passes. The live and saved rings have separate
last writers. The ordinary incremental chat API still supports editing
the last token and uses its own snapshot boundary.

## How much did the math change?

Each of 20 fixtures contributes 11 decisions with fixed intervening IDs.
No sampled choice affects the next comparison. We measured differences
against the same saved scalar reference, including all three pass vectors
and the logits. TV is total variation distance between the next-token
distributions, averaged over the 220 positions.

| Path | Direct changed IDs | Incremental changed IDs | Mean direct TV | Restored vs fresh incremental |
|---|---:|---:|---:|---:|
| [Default reference arithmetic](results/compute-exact.jsonl) | 0 | 0 | 0 | 20/20 byte-identical |
| [Tensor, BF16 activations](results/compute-bf16.jsonl) | 4 | 4 | 0.0306 | 20/20 byte-identical |
| [Tensor, wide NVFP4 activations](results/compute-drift.jsonl) | 6 | 5 | 0.0401 | 20/20 byte-identical |

The largest single direct TV distance in the last row was 0.292.
Agreement on a first ID says little about later decisions. Record the
mode and hold the split points fixed in fork studies. Leave both options
off for exact reference replay.

## Reproduce

Use the [release environment](tensor-prefill.md#reproducing-it) and a
fresh output directory per command. Set `MODEL` to the release directory
and `BUILD` to the actual local vLLM build and configuration label.
The paired commands expect that server on loopback port 8004.

```sh
make -C native/decode -j4
make -C bench/roof build/check_scaled
bench/roof/build/check_scaled
python native/decode/attention_test.py
(cd native/decode && /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_121 \
  residual.cu residual_test.cu -o /tmp/ink-residual && /tmp/ink-residual)
python -m bench.prefill "$MODEL" --window 2048 --mma-attention --nvfp4-prefill --repeats 9
python -m bench.cold_sweep "$MODEL" long --port 8004 --baseline-build "$BUILD" \
  --tensor-prefill --nvfp4-prefill --long --repeats 24
python -m bench.audit_long long/sweep.jsonl --captures long
python -m bench.matched "$MODEL" pairs --port 8004 --baseline-build "$BUILD" \
  --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 --host gb10-release-a \
  --tensor-prefill --nvfp4-prefill --repeats 8
python -m bench.audit_pairs "$MODEL" pairs
python -m bench.cold_sweep "$MODEL" notes --port 8004 --baseline-build "$BUILD" \
  --tensor-prefill --nvfp4-prefill --notes --repeats 2
python -m bench.audit_long notes/sweep.jsonl --captures notes --notes-model "$MODEL"
python -m bench.check_windows "$MODEL" reference.npz --capture
python -m bench.check_windows "$MODEL" reference.npz --exact
python -m bench.check_windows "$MODEL" reference.npz
python -m bench.check_windows "$MODEL" reference.npz --nvfp4-prefill
TREPANNINK_NUMERIC_MODEL="$MODEL" python -m unittest discover -s tests -p test_tensor_prefill.py
```

To collect the kernel profile separately, use Nsight Systems on GB10.

```sh
nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o compute \
  python -m bench.compute "$MODEL" compute-meta.json
nsys export --type sqlite -o compute.sqlite compute.nsys-rep
python -m bench.compute compute.sqlite compute-meta.json --report compute-kernels.json
```

Public timing rows can be checked with
`python -m bench.audit_long bench/results/compute-long.jsonl` and
`python -m bench.audit_long bench/results/compute-notes.jsonl --notes-model "$MODEL"`.
The optional `--captures` pass also needs the original local binary rows
and observation files. The native CLI and server both accept
`--tensor-prefill --nvfp4-prefill`. The archive records the two settings
in every observation and in its receipt.
