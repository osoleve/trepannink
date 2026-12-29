"""Measure greedy MTP prefix agreement with serial native verification.

Run OPENBLAS_NUM_THREADS=4 python -m bench.mtp MODEL --ids ... --blocks 2
with a verified release and a built native decoder. This diagnostic uses
fixed lengths, ignores stop tokens and prints neither scores nor tokens.
"""
import argparse
from contextlib import ExitStack
import json
from time import perf_counter

import numpy as np

from trepannink.engine import VOCAB
from trepannink.mtp import Proposer, debug_taps
from trepannink.native import Decoder


def measure(decoder, proposer, ids, blocks, reference=None):
    decoder.reset()
    taps = []
    for i, token in enumerate(ids):
        anchor, _, states = decoder.step(token, predict=i == len(ids)-1, debug=True)
        taps.append(debug_taps(states))
    rows = []
    for _ in range(blocks):
        start = perf_counter()
        proposal, _scores = proposer.propose(np.stack(taps), anchor)
        draft = perf_counter() - start
        comparison = {}
        if reference is not None:
            expected, cpu_scores = reference.propose(np.stack(taps), anchor)
            different = np.flatnonzero(expected != proposal)
            same = int(different[0]) if different.size else len(proposal)
            # The first differing ID still has identical input history.
            end = min(len(proposal), same+1)
            error = np.abs(_scores[:end] - cpu_scores[:end])
            comparison = dict(cpu_matching_prefix=same, compared_rows=end,
                              mean_abs_error=float(error.mean()), max_abs_error=float(error.max()))
        accepted = 0
        for token in proposal:
            # Always consume a target prediction. A rejected guess never
            # enters the cache or the context used for the next draft.
            anchor, _, states = decoder.step(anchor, debug=True)
            taps.append(debug_taps(states))
            if token != anchor:
                break
            accepted += 1
        if accepted == len(proposal):
            anchor, _, states = decoder.step(anchor, debug=True)
            taps.append(debug_taps(states))
        rows.append(dict(accepted_prefix=accepted, proposed=len(proposal), draft_seconds=draft,
                         **comparison))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--ids", type=int, nargs="+", required=True)
    p.add_argument("--blocks", type=int, default=1)
    p.add_argument("--cuda", action="store_true", help="use the CUDA draft")
    p.add_argument("--compare", action="store_true", help="compare CUDA scores to CPU on matching histories")
    args = p.parse_args()
    capacity = len(args.ids) + 8*args.blocks
    if args.blocks < 1 or capacity > 65536 or not all(0 <= t < VOCAB for t in args.ids):
        p.error("expected valid prompt IDs and at least one block within 65536 positions")
    if args.compare and not args.cuda:
        p.error("--compare requires --cuda")
    if args.cuda and capacity - 8 > 8192:
        p.error("CUDA draft supports at most 8192 committed positions before a block")
    cpu = Proposer(args.model)
    with ExitStack() as stack:
        proposer = cpu
        if args.cuda:
            from trepannink.mtp_cuda import GpuProposer
            proposer = stack.enter_context(GpuProposer(cpu))
        decoder = stack.enter_context(Decoder(args.model, capacity))
        rows = measure(decoder, proposer, args.ids, args.blocks, cpu if args.compare else None)
        print(json.dumps(rows))


if __name__ == "__main__":
    main()
