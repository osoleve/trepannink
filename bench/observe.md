# One frame per decision

`trepannink.observe` needs NumPy, not a GPU. Pass immutable `engine.Record`
objects from the decoder or a trusted archive reader. Neither function keeps
history, writes files or sends data. Consume lazily; bound any UI queue.

```python
import json
from trepannink.observe import observe, compare

frames = (json.dumps(observe(r), allow_nan=False) for r in records)
change = compare(left, right)  # optional, one aligned pair
```

## `observe(record)`

Exactly these JSON fields, all numbers finite:

| Field | Meaning |
| --- | --- |
| `request` | Unsigned 64-bit integer ID. Use a lossless JSON reader above JavaScript's safe integer range. |
| `step`, `position` | Zero-based decision index and absolute index of the last input token, both integers. Prefill predicts at step 0. |
| `prefix_sha256` | 64 lowercase hex characters for the input IDs through `position`, packed uint32 little-endian, excluding this choice. |
| `token` | Actual chosen integer ID, not necessarily the winner. |
| `top2_ids`, `top5_ids` | Arrays of two and five integer IDs in descending softcapped logit order, lower ID first on ties. |
| `margin` | Highest minus second-highest logit, zero on ties. |
| `chosen_rank` | One-based integer rank of `token` in the same full ordering. |
| `chosen_logprob` | Natural log probability of `token` under full vocabulary softmax at unit temperature, **not** the sampling probability after temperature or top-p. |
| `pass_rms` | Three root mean squares of layer 17 endpoints, passes 1, 2, 3. |
| `pair_relative_l2` | Three symmetric distances for pass pairs (1,2), (1,3), (2,3). |

Distance is `norm(a-b) / max(norm(a), norm(b))` using Euclidean norms.
It ranges from 0 to 2; two zero vectors give 0, just one gives 1. BF16
words are expanded as the high 16 bits of FP32, then reduced in FP64.
Log probabilities use max-shifted FP64 arithmetic. Work scans a fixed
vocabulary per frame; include this overhead if timing active observation.

## `compare(left, right)`

Returns only `shared_prefix` (boolean: same absolute position and prefix
hash) and `pass_relative_l2` (three distances between corresponding passes
in order, or JSON null if the prefixes differ). Request IDs and local steps
can differ. The first different choice is comparable; later different
histories are not. No archive scan or alignment search is performed.

Invalid coordinates, digest syntax, token range, payload size or nonfinite
arrays raise `ValueError`. This is not an archive audit: verify provenance,
model compatibility and prefix construction separately. Distances alone do
not explain a decision. No prompt, text, full logits or endpoint payloads
are emitted, but IDs can reveal text and digests can link histories. Keep
real frames private.

Synthetic checks: `python3 -B -m unittest tests.test_observe`.
