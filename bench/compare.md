# Where did the decisions diverge?

Run from the repository root with Python 3.11+ and NumPy. Supply two stationary,
finished greedy archives, their identical original prompt IDs, and a new HTML
filename in an existing private directory outside both archives.

```sh
python -B bench/compare.py traces/a traces/b --ids 11 22 33 --output traces/comparison.html
python -B -m unittest bench.test_compare
```

Open the file locally with JavaScript enabled. It contains everything needed to
read the comparison offline. A is the first directory and B the second. The
opening view shows the first different choice. If the winners agree it
shows the first change in endpoints or probabilities, or decision one
for identical traces. The map uses one RMS scale for all three passes.
If several choices share a pixel the largest RMS in that group is shown.
Click the map or use Prev, Next, or the slider to inspect decisions
with the same input prefix. Decision numbers start at one. If the shorter
archive ends first, no comparison is possible for the remaining choices.

The [greedy audit](audit_capture.md) checks both archives in full before report
creation. A differing decision shows A’s winner above B’s winner with both
softcapped FP32 logits for each ID. When both choose the same ID, row two shows
the runner-up with the smaller winning gap across runs, breaking equal gaps
by lower token ID. The signed margin is row one minus row two. Each winning
gap compares that run’s highest and second-highest scores over all IDs. A tie
has zero gap and selects the lowest ID.

Total variation is half the L1 distance between the two full softmax
distributions, computed in FP64. Each pass compares the 2,304 layer 17
coordinates after BF16 decoding. RMS difference is the square root of the
mean squared coordinate difference. Cosine is undefined for a zero vector.
These metrics describe differences without attributing a cause.

Treat the report as private. It contains numeric candidate IDs and scores,
which can reveal generated text, as well as aggregate metrics and run labels.
It omits prompt IDs, paths, tensor payloads, token text, and timings. Arguments
can appear in process listings and shell history. Existing files are never
overwritten. Creation requests mode 0600 on POSIX. On Windows, use a folder
with restricted inherited permissions. An audit checks internal consistency
and any recorded digests. It cannot authenticate the source or establish
that two model configurations match.
