# Offline greedy decision audit

From the repository root with Python 3.11+ and NumPy, supply a finished
private capture with its original prompt IDs and preferably its generation limit.

```sh
python -B bench/audit_capture.py CAPTURE --ids 11 22 33 --steps 8
python -B -m unittest discover -s bench
```

IDs are visible in shell history and process arguments. Use an isolated host.
Success (0) prints JSON with `steps`, `tied_steps` (multiple exact maxima)
and any supported precision and output vocabulary markers. Failure (1)
reports the reason on stderr. Usage errors exit 2.

For [INK-8859-1](ink-8859-1.md), the auditor checks the pinned digest and
length of `output_ids.i32`, validates the vocabulary fields in each NPZ,
and maps the first maximum back to the original token ID before checking
feedback and hashes. The check covers all 104,530 retained scores.

The audit reads one current `archive` decision at a time (stored NPZ, NPY
1.0, scalar Unicode JSON, no pickle). It checks all three BF16 endpoints as
raw little-endian uint16 words and all FP32 logits for shape, type and
finiteness. NumPy argmax must select the first maximum. Only temperature
zero is supported; valid top-p is recorded but inactive. Retained count must
be one. The seed must reproduce every Python uniform, even in greedy mode.
Request, settings, seed, intervention label and eager/cuda readout must be
stable. The audit checks positions, ordered little-endian uint32 prefix and
output hashes, exact file inventory, default stop IDs and both receipt digests.

Current CLI receipts also record the generation limit, backend, checkpoint
SHA-256 and a hash of the ordered binary SHA-256 digests of the NPZ files.
The audit checks the record hash and requested limit. Only a final default
stop token permits early completion. Supply `--steps` for legacy receipts,
which lack these fields and cannot detect substitution of finite states.

Use a stationary, trusted local directory. The audit checks internal consistency.
It cannot authenticate a rewritten receipt, identify the actual model, replay
the forward pass, check custom stop policies or validate the intervention.
