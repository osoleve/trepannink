# Trepannink

**Glitchlab hackathon 01** · Inkling 2 Mini on a DGX Spark

What happened just before the model reached for a forbidden tool? We want
to save the state, fork the decision, change a single pass and watch what
happens next. Can we keep that instrument running and still beat vLLM?

Trepannink is a research inference engine for Inkling 2 Mini on NVIDIA GB10.
C++ and CUDA run the language model. A Python reader gets all three loop
endpoints and the full score vector for each prediction by default.

[INK-8859-1 and the six-pair comparisons](bench/ink-8859-1.md) · [Prompt tails and sampling drift](bench/four-partial.md) · [Lossless cache and scale packing](bench/four-compact.md) · [Four-client expert bandwidth](bench/four-experts.md) · [The Last Note at four clients](bench/four-attention.md) · [Long prompt results and numerical checks](bench/compute.md) · [GB10 roofline](bench/roofline.md) · [What helped prefill](bench/tensor-prefill.md) · [Matched vLLM timings and validation](bench/release-results.md) · [Native speed comparison](bench/paired-results.md) · [Correctness checks](bench/native-results.md) · [Compare two forks](bench/compare.md) · [How to score a speed claim](bench/README.md)

**Research preview.** Hardware checks cover release and TML-d24. See
[why two candidates tied](bench/numerics.md) for the release precision
check. The speed measurements are exploratory.

## Watch a decision

Download the [instrument room](instruments/README.md) and open any of its
three standalone HTML files locally. No GPU, account or build required.

* **Differential Organ** plays two forks side by side. Start at decision
  four. Both forks pick the same token. Watch the third pass move after
  an edit to the second. Export a silent WebM or a sequence of frames.
* **Switching Exchange** shows which eight experts ran on each of the 48
  layer visits. Compare two recordings at the same prefix.
* **Probability Press** follows a growing file of decisions and shows
  where a sampled token ranked against the leaders.

The Organ starts with a measured fork. The other two open on synthetic
examples. See the [loopback chat guide](bench/serving.md) for recording
instructions, the Hermes check and performance results.

## Try the native decoder

Run from the repository root on Linux aarch64 with a GB10, CUDA 13 NVCC,
a C++17 host compiler, Python 3.11+ and NumPy. We tested Python 3.12.13,
CUDA 13.0.88 and NumPy 2.2.6. Supply your own authorized local checkpoint
at `/model`. See the [pinned hashes](trepannink/loop.py). This repository
contains no weights. Run research checkpoints with read-only weights in an
isolated GPU environment without network access or tools. Use private output
directories. The runner takes token IDs and never executes the output.

```sh
make -C native/decode -j4
python -m trepannink /model /tmp/first-run --backend native --pipeline --ids 11 22 33 --steps 8
python -B bench/audit_capture.py /tmp/first-run --ids 11 22 33 --steps 8
```

The native CLI and Python decoder keep the previous BF16 projection
rounding for replay. Add `--head-dtype float32` to use the release chat
server's default. Both modes store FP32 scores. For matched comparisons,
set the same precision on both sides and check the capture receipts.

Each run needs a new output directory. The CLI saves one NPZ per prediction
and finishes with `complete.json` binding the requested limit, backend,
checkpoint and ordered record hashes. A missing receipt means an incomplete
capture. The [audit](bench/audit_capture.md) checks greedy decisions offline.
For serial sampling omit `--pipeline` and add `--temperature 0.65 --top-p 0.95 --seed 77`.

### Try the experimental output vocabulary

[INK-8859-1](bench/ink-8859-1.md) keeps the full input vocabulary and
computes 104,530 of 200,058 output scores. Sampling normalizes over those
rows, which can change answers. Use the default for full-vocabulary analysis.

```sh
make -C native/decode -j4 ink-8859-1
python -m trepannink /model /tmp/ink-run --backend native --ink-8859-1 --ids 11 22 33 --steps 8
python -B bench/audit_capture.py /tmp/ink-run --ids 11 22 33 --steps 8
```

The flag also works with `trepannink.serve`, `bench.last_note` and
`bench.live_last_note` on the native candidate. Omit the flag for the
standard build. The reference backend and MTP require the full vocabulary.

### Choose a speed path

Start with `--pipeline` for general greedy decoding. For repeated passages or
structured text, try `--lookahead` in its place. When a suffix repeats,
Trepannink can try the previous continuation alongside the current input.
The model verifies the guess before releasing a second prediction. Wrong
guesses cost time. Both modes keep the full trace and the same tie rule.
Sampling and interventions use the serial path. For CUDA sampling build
`make -C native/sampler` and add `--gpu-sampling` with a positive temperature.
For a concentrated top-p distribution, try [`--small-nucleus`](bench/four-nucleus.md)
with CUDA sampling. See also [the four-client value kernel tests](bench/four-values.md).
To try a learned proposer on release, build `make -C native/mtp` and use
`--mtp` instead of `--pipeline`. This [draft path](bench/mtp.md) is experimental.

The native decoder reads prompt IDs in pairs and uses a lossless cache for
the attention and output weights. Packing once at load time uses about
1.55 GiB of extra GPU memory. Use `--packing none` to save that memory.
Use `--block-prefill` to process up to 32 prompt positions together and
predict from the last row of an unedited text block. The single-stream chat
server enables it by default. See [first-token timings by prompt length](bench/attention-tiles.md).
For experiments with long prompts, `--tensor-prefill` turns on BF16 tensor
cores and groups up to 2,048 positions on a single stream. It implies
block prefill in the native CLI. **This can change the chosen token.**
Keep it off for exact replay and keep request boundaries fixed when
comparing forks.

On GB10, add `--nvfp4-prefill` alongside `--tensor-prefill` for block-scaled
expert products. On our two fixed cold prompts the median time to the first
streamed ID was **275 ms at 1,024 tokens** and **511 ms at 2,048** with
all three pass endpoints and the full logits captured. The local eager
vLLM server took 308 and 645 ms. See [scope, drift and raw pairs](bench/compute.md)
before choosing a mode. Both options are off by default.

The chat server adds several options on top of those. `--partial-tiles`
finishes a longer prompt in the wide pass and sizes full attention to the
live history. [It can change answers](bench/four-partial.md), so keep the
setting fixed across forks. `--compact-decode` packs the keys and expert
scales [without changing any bits](bench/four-compact.md). It needs
`--lanes 4` and a `--capacity` of at most 16,384. We measured both with
four clients.

With `--partial-tiles`, try [`--linear-continuations`](bench/four-linear.md)
to process a cached prompt's next 256 or more prefill rows together.
It changes rounding and can change sampled replies. Leave it off to
repeat earlier runs. The [four-client diagnostics](bench/four.md)
separate delays from slow readers and prompt processing.

```sh
python -m trepannink.serve /model --lanes 4 --tensor-prefill --nvfp4-prefill \
  --partial-tiles --compact-decode
```

Use `--serial-prefill` for a one-position prompt baseline. Python equivalents
are `Decoder(..., packing="none", paired_prefill=False)` and
`d.generate(..., lookahead=True)`.

## Fork a decision

```sh
python -B -m bench.fork_demo /model /tmp/forks
```

Open `/tmp/forks/comparison.html` locally. A is untouched. B adds one to
each coordinate after pass two on decision four. This deliberately blunt
edit tests the wiring. The report compares both scores and all three
endpoint vectors up through the first different choice. After that, the
histories differ. Add `--window-check` to test restoration across the
1,024-token sliding window as well.

```python
import numpy as np
from trepannink.native import Decoder

ids = [11, 22, 33]
delta = np.ones(2304, dtype=np.float32)
with Decoder("/model", capacity=32) as d:
    d.save_prefix(ids[:-1])
    clean = list(d.generate(ids, steps=8, reuse=True, pipeline=True))
    fork = list(d.generate(ids, steps=8, reuse=True,
                edit=lambda i: (2, delta) if i == 3 else None,
                intervention="add-one-pass2-step3"))
    assert clean == list(d.generate(ids, steps=8, reuse=True))
    words, scores = fork[3].arrays()
    passes = (words.astype(np.uint32) << 16).view(np.float32)
    print(passes.shape, scores.shape)
```

Save a nonempty prefix **before** the final input token that produces the
decision. The decoder owns one replaceable snapshot of all 48 visits' KV and
convolution state. Each restore checks the supplied prefix. Steps start at zero,
passes at one. The edited endpoint feeds the next pass or the tail layers.
Edit callbacks run on the serial path. Use one decoder owner at a time and close
a partially consumed generator before starting a new one.

## What we capture

| Per prediction | Content |
| --- | --- |
| Three 2,304-wide BF16 vectors | Output of layer 17 on each pass through layers 6–17, zero-based |
| 200,058 FP32 scores | Softcapped logits before sampling |
| Decision | Token, seed, uniform draw, sampler settings and retained support size |
| Provenance | Request, step, position, prefix digest, readout and intervention label |

The default payload is **814,056 bytes** of vectors and scores, plus a
four-byte token ID and metadata. INK-8859-1 keeps the same three vectors
and a shorter score array for a **431,944-byte** payload. Its score index
maps back to an original token ID via `row.output_map.token(index)`.
Use `row.score_index(id)` to find a retained token's score. The last prompt
position produces the first prediction. Each native read checks trace identity,
finite values and the GPU argmax on CPU. The mapped ring lets the CPU verify a
completed record while the GPU works on the next one. Queued greedy runs keep
up to three predictions in flight. Stopping or cancelling drains and discards
any unused work. Serial sampling uses a NumPy FP64 CDF and stores the actual
sampled ID. For replay use `trepannink.native.select(scores, row.uniform, row.settings)`.
Its first return value is a score index. Map it back to a token ID when
`row.output_map` is present.

The normal stream omits prompt interiors, attention maps and per-expert
activations. For diagnosis, `d.step(token, debug=True)` returns the greedy
ID, payload and 338 BF16 vectors including seven states at every layer visit.
See the [native implementation](native/decode/decoder.cu) and
[mapped transport](native/README.md).

### Inspect the experts

Use a fresh decoder or call `d.reset()` before stepping through a sequence.
Supply a routes buffer to see all 128 corrected scores, the eight experts
that actually ran, and their mixing weights at each visit. Save a copy per
position if you reuse the buffer. The diagnostic bypasses the CUDA graph.

```python
from trepannink.native import ROUTE, route_margins

with Decoder("/model", capacity=32) as d:
    routes = np.empty(48, dtype=ROUTE)
    for token in ids:
        winner, payload, states = d.step(token, debug=True, routes=routes)
        gaps = route_margins(routes)
        visit = int(gaps.argmin())
        print(visit, routes["id"][visit], gaps[visit])
```

The gap is the eighth corrected score minus the ninth. A small gap means
the expert set could be sensitive to rounding. The correction bias affects
selection only. The mixing weights are normalized to sum to eight.

## Scope and checks

The native CLI runs three passes and admits up to 65,536 total tokens.
The reference CLI retains its 32,768 limit. A long cold prompt is expensive.
The loader pins the config, tokenizer and shard and checks the packed tensor
layout. It recognizes release and TML-d24. Base is unsupported. Only release
is eligible for [chat serving](bench/serving.md), including optional
[inline images](bench/vision.md) or up to four concurrent text lanes.

```sh
python -B -m unittest discover -s tests
python -B -m unittest discover -s bench
make -C native test
make -C native/head test
make -C native/head test-packed
```

The CPU reference tests use PyTorch. For the eager GPU reference,
`--backend reference` is the CLI default. `--readout cuda` replaces just
its output head. We used PyTorch 2.13.0+cu130, Transformers 5.24.1,
Accelerate 1.16.0, tokenizers 0.23.3 and safetensors 0.8.0.
The [reference API](trepannink/loop.py) also supports selected prompt positions
and alternative depths. For layer replay and the validation limits, see
[the native results](bench/native-results.md).

## Reporting a problem

Include the commit, GPU, CUDA version, command and a minimal synthetic
reproduction. Keep model data, real prompts, generated traces, reports
and credentials out of public issues and pull requests.
