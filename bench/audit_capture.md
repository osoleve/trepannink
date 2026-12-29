# Offline greedy decision audit

From the repository root with Python 3.10+ and NumPy, point this at a finished,
private capture with its original prompt IDs and preferably its generation limit:

```sh
python -B bench/audit_capture.py CAPTURE --ids 11 22 33 --steps 8
python -B -m unittest discover -s bench
```

IDs are visible in shell history and process arguments. Use an isolated host.
Success (0) prints only JSON counts: `steps` and `tied_steps` (multiple exact
maxima). Failure (1) reports the reason on stderr; usage errors exit 2.

The audit reads one current `archive` decision at a time (stored NPZ, NPY
1.0, scalar Unicode JSON, no pickle). It checks all three BF16 endpoints as
raw little-endian uint16 words and all FP32 logits for shape, type and
finiteness. NumPy argmax must select the first maximum. Only temperature
zero is supported; valid top-p is recorded but inactive. Retained count must
be one. The seed must reproduce every Python uniform, even in greedy mode.
Request, settings, seed, intervention label and eager/cuda readout must be
stable. The audit checks positions, ordered little-endian uint32 prefix and
output hashes, exact file inventory, default stop IDs and both receipt digests.

**Limits:** The receipt records actual count, not requested length or stop
policy. Without `--steps`, a consistently shortened archive can pass. With it,
only a final default stop token permits early completion. Custom stops are
out of scope. The receipt does not bind tensor bytes, model version or run
identity. A coherent substitution or stale finite states with correct metadata
can pass. This is internal consistency, not authentication, model replay,
cache validation, intervention verification or agreement with another engine.
Use a stationary local directory, not an untrusted archive sandbox.
