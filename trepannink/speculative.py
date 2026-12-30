"""Greedy DSpark proposals verified in pairs by the native target decoder.

Only target decisions become records. Draft scores never enter the trace.
"""
import hashlib
import random
import struct

import numpy as np

from .chat import STOP_IDS
from .engine import Record, VOCAB, WIDTH
from .mtp_cuda import MAX_CONTEXT
from .sampling import Settings


def _draft(proposer, taps, anchor):
    # Drop the large draft score matrix before returning to target decode.
    guesses = proposer.propose(taps, anchor)[0]
    if not 1 <= len(guesses) <= 7 or any(
        type(t) is not int and not isinstance(t, np.integer) or not 0 <= t < VOCAB
        for t in guesses
    ):
        raise ValueError("expected one to seven valid draft IDs")
    return [int(t) for t in guesses]


def generate(decoder, proposer, ids, *, steps, seed=77, request=0, stop_ids=STOP_IDS):
    """Yield native greedy Records with the same RNG and prefix chain as Decoder.generate.

    Taps describe consumed inputs, excluding the next anchor. A rejected
    guess leaves exactly one committed input. A second target decision is
    always authoritative even if it invalidates the remaining proposals.
    """
    if getattr(decoder, "output_map", None) is not None:
        raise ValueError("MTP requires a full-vocabulary target")
    ids = list(ids)
    if decoder._active:
        raise RuntimeError("finish or close the previous trajectory")
    if (not ids or any(type(t) is not int or not 0 <= t < VOCAB for t in ids)
            or type(steps) is not int or steps < 1 or len(ids)+steps-1 > decoder.capacity
            or len(ids)+steps > 65536 or type(seed) is not int
            or type(request) is not int or not 0 <= request < 2**64):
        raise ValueError("invalid generation length or IDs")
    # No opportunity to verify a pair after the initial target decision.
    if len(ids) > MAX_CONTEXT or steps < 3:
        yield from decoder.generate(ids, steps=steps, seed=seed, request=request, stop_ids=stop_ids)
        return

    stop_ids = frozenset(stop_ids)
    prefix = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids))
    rng = random.Random(seed)
    settings = Settings(0, 1)
    taps = np.empty((min(MAX_CONTEXT, len(ids)+steps-1), 4, WIDTH), np.uint16)
    decoder.reset()
    decoder.cached_tokens = 0
    decoder._active = True
    try:
        for pos, token in enumerate(ids[:-1]):
            decoder._step(token, predict=False)
            taps[pos:pos+1] = decoder._last_taps(1)

        token = ids[-1]
        draft = []
        i = 0
        while i < steps:
            pos = len(ids) - 1 + i
            if i and i+1 < steps and pos <= MAX_CONTEXT and not draft:
                draft = _draft(proposer, taps[:pos], token)

            # Never ask the target to consume a stop ID or run past the budget.
            if draft and i+1 < steps and pos <= MAX_CONTEXT and draft[0] not in stop_ids:
                decisions = decoder._verify_pair(token, draft[0], request, i)
                # The last remaining guess can still buy a second target row.
                if len(decisions) == 2 and len(draft) > 1 and decisions[1][0] == draft[1]:
                    draft = draft[2:]
                else:
                    draft = []
            else:
                chosen, payload, _ = decoder._step(token, request=request, step=i)
                decisions = [(chosen, payload)]
                draft = []

            count = len(decisions)
            if pos+count <= MAX_CONTEXT and i+count+1 < steps:
                taps[pos:pos+count] = decoder._last_taps(count)
            for token, payload in decisions:
                yield Record(request, i, len(ids)+i-1, prefix.hexdigest(), settings,
                             seed, rng.random(), token, payload, 1, "none", "cuda")
                if token in stop_ids:
                    return
                prefix.update(struct.pack("<I", token))
                i += 1
    finally:
        decoder._active = False
