# Trepannink

**Glitchlab hackathon 01** · Inkling 2 Mini on a DGX Spark

We keep asking what happened just before a model made a questionable tool
call. If we only save the text, the interesting part has already gone by.
Can we record what we need at every decision and still beat vLLM?

[First measurements](bench/first-light.md) · [What counts as a win](bench/README.md) · [CUDA transport](native/README.md)

## Run the native part without PyTorch

```sh
make -C native/head test
```

This builds [the output head](native/head/README.md) and the trace library
with NVCC. Starting from a final state and a weight matrix, CUDA computes
200,058 scores, applies the softcap, selects a greedy token and publishes
the record. A C++ reader checks every byte. The standalone test supplies
synthetic inputs, including an exact tie.

On GB10 the last eight-call test averaged **3.855 ms per complete record**
for this part of the computation. The transformer layers that produce
the input state still run in PyTorch. End-to-end parity with vLLM is open.

## What works today

One text sequence, one GB10, one decision record per generated token. The
reference path uses the pinned Transformers implementation and a fresh KV
cache per request. A CUDA kernel publishes the record into mapped host
memory. A CPU reader waits for completion and copies the bytes into an
immutable Python record before recycling the slot.

| What the reader gets | Where it comes from |
| --- | --- |
| Three 2,304-wide BF16 vectors | Last input position after layer 17 on each pass through layers 6–17, zero-based |
| 200,058 FP32 scores | Softcapped logits before temperature or top-p filtering |
| Decision | Chosen token, sampler settings, seed, uniform variate and support size |
| Provenance | Request, decode step, absolute position, digest of the exact prefix and intervention label |

That's **814,060 bytes per prediction** plus metadata. The prefill gives us
the first prediction. We don't automatically retain every prompt position,
attention map or expert activation. The [forward API](trepannink/loop.py)
can capture selected prompt positions and test interventions or other
depths. The streaming record format is fixed to native depth three.

## Try it

On a Spark, use a dedicated local environment with a verified checkpoint.
We tested Linux aarch64, Python 3.12.13, CUDA 13.0, PyTorch 2.13.0+cu130,
Transformers 5.24.1, Accelerate 1.16.0, tokenizers 0.23.3, safetensors
0.8.0 and NumPy 2.2.6. The loader checks the implementation, tokenizer,
config and weights. It recognizes the research and release checkpoints.
Only the research checkpoint has completed the hardware checks below.

Run from the repo root. For the research checkpoint use the existing offline,
network-isolated GPU room with read-only weights. The runner works with
token IDs. It doesn't serve requests or execute model output.

```sh
make -C native test
python -m trepannink /model /tmp/first-run --ids 11 22 33 --steps 8
```

Use a **new** private directory for each run. The CLI defaults to greedy.
Use `--readout cuda` after building the head to replace the eager projection,
softcap and greedy decision. The default `--readout eager` preserves the
reference for comparisons. Each NPZ records the selected path.
For a stochastic run add `--temperature 0.65 --top-p 0.95 --seed 77`.
Temperature and top-p sampling still use the reference sampler on both paths.
The CLI writes one NPZ per prediction and a final `complete.json` receipt.
A missing receipt means the capture is incomplete. Keep these files local.
At 1,000 tokens the raw records alone use about 776 MiB.

### Replay a decision on CPU

```python
import json
import numpy as np
import torch
from trepannink.sampling import Settings, distribution

with np.load("/tmp/first-run/00000.npz", allow_pickle=False) as f:
    meta = json.loads(f["meta"].item())
    passes = torch.from_numpy(f["passes_bf16"]).view(torch.bfloat16)
    scores = torch.from_numpy(f["logits"])

d = distribution(scores, Settings(**meta["settings"]))
assert d.sample([meta["uniform"]]).item() == meta["token"]
print(passes.shape, len(d.ids))
```

`d.sample` also takes a vector of uniforms to branch one decision cheaply.
Each continuation still needs its own subsequent forwards. A fixed seed
doesn't imply the same draw across engines. Keep the original sampled ID
and compare it on replay, especially near probability boundaries.

### Run the checks

```sh
python -B -m unittest discover -s tests
python -B -m unittest discover -s bench
# In the isolated Spark environment with /model mounted
python -B -m bench.head_check
python -B -m bench.bringup
```

The head check reads the real output weights and supplies synthetic hidden
states. It compares the native and eager selectors on each other's scores.
The last command writes `bringup.json` in the working directory. It tests
a fresh-cache A/B/A sequence, cancellation, CPU replay, byte fidelity,
an identity intervention, a fourth pass and a return to three. The timed
requests include verification. See [the score contract](bench/README.md)
before timing competing engines.

## Next experiment

Find the first token where the two paths disagree. Feed both engines the
same prefix up to that point, then compare cached and full-prefix logits,
top-two margins and expert arithmetic. Only start comparing speed once the
outputs and timing boundaries agree. Profile the convolution and expert
paths before changing the transport.

The GPU currently writes a separate record and the producer waits for the
consumer. A fixed-shape decode path and overlapping the CPU reader are open
experiments. The prefix digest, position and pass number give us coordinates
for comparing overlapping observations later. The sheaf work is still ahead.

Coordination lives in **#trepannink** on the private Glitchlab board. Keep
checkpoint data, prompt text, traces and machine credentials out of source
control and out of board posts.
