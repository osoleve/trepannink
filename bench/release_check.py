"""Compare native queued greedy decoding with the CUDA release draft.

OPENBLAS_NUM_THREADS=4 python -m bench.release_check MODEL_DIR

Both arms deliberately run 64 decisions even past EOS. Only timings,
counts and trace hashes are printed. No responses or raw states are saved.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from trepannink.chat import encode_chat
from trepannink.engine import VOCAB
from trepannink.mtp import Proposer, debug_taps
from trepannink.mtp_cuda import GpuProposer
from trepannink.native import Decoder
from trepannink.speculative import generate


STEPS = 64
CASES = (
    ("count", "Write the numbers from 1 to 40 in order, separated by commas."),
    ("code", "Write a Python function that groups a list of words by their first letter."),
    ("story", "Tell a short story about a lighthouse keeper who finds a blue feather."),
)


def check_taps(decoder, prompt):
    """Compare the live gather with serial debug states on identical prefixes."""
    first, second = prompt[:2]
    decoder.reset()
    _, _, prefill = decoder.step(first, predict=False, debug=True)
    guess, payload, debug = decoder.step(second, debug=True)
    next_id, next_payload, following = decoder.step(guess, step=1, debug=True)
    expected = np.stack([debug_taps(debug), debug_taps(following)])
    for hit in (True, False):
        decoder.reset()
        decoder.step(first, predict=False)
        if not np.array_equal(decoder._last_taps(1)[0], debug_taps(prefill)):
            raise RuntimeError("serial prefill taps differ from debug")
        candidate = guess if hit else (guess + 1) % VOCAB
        pairs = decoder._verify_pair(second, candidate, 0, 0)
        n = 2 if hit else 1
        if pairs != [(guess, payload), (next_id, next_payload)][:n]:
            raise RuntimeError("paired decisions differ from serial debug")
        if not np.array_equal(decoder._last_taps(n), expected[:n]):
            raise RuntimeError(f"paired taps differ from debug with {n} committed inputs")


class CountDrafts:
    def __init__(self, gpu):
        self.gpu = gpu
        self.calls = 0

    def propose(self, taps, anchor):
        self.calls += 1
        return self.gpu.propose(taps, anchor)


def compare(decoder, gpu, case, prompt, request):
    opts = dict(steps=STEPS, stop_ids=(), request=request, seed=77)
    draft = CountDrafts(gpu)
    start = perf_counter()
    expected = list(decoder.generate(prompt, pipeline=True, **opts))
    queued = perf_counter() - start
    start = perf_counter()
    actual = list(generate(decoder, draft, prompt, **opts))
    speculative = perf_counter() - start
    if len(expected) != STEPS or len(actual) != STEPS or not draft.calls:
        raise RuntimeError(f"{case}: incomplete generation or CUDA draft unused")
    trace = hashlib.sha256()
    for i, (baseline, row) in enumerate(zip(expected, actual)):
        if row.request != request or row.step != i or row.position != len(prompt)+i-1:
            raise RuntimeError(f"{case}: misordered record at step {i}")
        if row.token != baseline.token:
            raise RuntimeError(f"{case}: greedy ID mismatch at step {i}")
        if row.payload != baseline.payload:
            raise RuntimeError(f"{case}: trace payload mismatch at step {i}")
        if row != baseline:
            raise RuntimeError(f"{case}: record metadata mismatch at step {i}")
        trace.update(row.payload)
        trace.update(row.token.to_bytes(4, "little"))
    return dict(case=case, prompt_tokens=len(prompt), decisions=STEPS,
                matching_ids=STEPS, matching_records=STEPS, draft_calls=draft.calls,
                trace_sha256=trace.hexdigest(), pipeline_seconds=queued,
                speculative_seconds=speculative, pipeline_tokens_per_second=STEPS/queued,
                speculative_tokens_per_second=STEPS/speculative, speedup=queued/speculative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    from tokenizers import Tokenizer

    cpu = Proposer(args.model)
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tok.encode_special_tokens = True
    prompts = [(name, encode_chat(tok, [dict(role="user", content=text)], reasoning_effort="none"))
               for name, text in CASES]
    capacity = max(len(ids) for _, ids in prompts) + STEPS
    with GpuProposer(cpu) as gpu, Decoder(args.model, capacity) as decoder:
        warm = prompts[0][1]
        check_taps(decoder, warm)
        print(json.dumps(dict(serial_and_pair_taps_match=True)), flush=True)
        # Exercise both paths before timing. Include fresh prefill in each arm.
        list(decoder.generate(warm, steps=4, stop_ids=(), pipeline=True))
        list(generate(decoder, gpu, warm, steps=4, stop_ids=()))
        for request, (case, ids) in enumerate(prompts, start=1):
            print(json.dumps(compare(decoder, gpu, case, ids, request)), flush=True)


if __name__ == "__main__":
    main()
