"""Fixed-size decision summaries. No history, I/O or sampler replay."""
import math
import re

import numpy as np

from .engine import Record, VOCAB
from .output import metadata


def _arrays(record):
    if not (type(record.request) is int and 0 <= record.request < 2**64
            and type(record.step) is int and type(record.position) is int
            and 0 <= record.step <= record.position < 2**63
            and type(record.token) is int and 0 <= record.token < VOCAB
            and isinstance(record.prefix_sha256, str)
            and re.fullmatch(r"[0-9a-f]{64}", record.prefix_sha256)):
        raise ValueError("invalid decision coordinates or token")
    words, scores = record.arrays()
    # BF16 words are the high half of IEEE binary32, not FP16 values.
    passes = (words.astype(np.uint32) << 16).view(np.float32)
    if not np.isfinite(passes).all() or not np.isfinite(scores).all():
        raise ValueError("nonfinite decision data")
    return passes.astype(np.float64), scores


def _relative(a, b):
    scale = max(np.linalg.norm(a), np.linalg.norm(b))
    return float(np.linalg.norm(a - b) / scale) if scale else 0.0


def observe(record: Record) -> dict:
    """Summarize the pre-sampler distribution over the active score table."""
    passes, scores = _arrays(record)
    token = record.score_index(record.token)
    chosen = scores[token]
    rank = 1 + np.count_nonzero(scores > chosen) + np.count_nonzero(scores[:token] == chosen)

    # Five linear scans avoid a vocabulary sort. argmax takes the lowest tied ID.
    work = scores.copy()
    ids = []
    for _ in range(5):
        winner = int(work.argmax())
        ids.append(winner)
        work[winner] = -np.inf
    peak = float(scores[ids[0]])
    shifted = scores.astype(np.float64)
    shifted -= peak
    logprob = float(shifted[token])
    with np.errstate(under="ignore"):
        np.exp(shifted, out=shifted)
    logprob -= math.log(shifted.sum())
    frame = dict(request=record.request, step=record.step, position=record.position,
                prefix_sha256=record.prefix_sha256, token=record.token,
                top2_ids=ids[:2], margin=peak - float(scores[ids[1]]), top5_ids=ids,
                chosen_rank=int(rank), chosen_logprob=logprob,
                pass_rms=np.sqrt(np.mean(passes**2, axis=1)).tolist(),
                pair_relative_l2=[_relative(passes[i], passes[j])
                                  for i, j in ((0, 1), (0, 2), (1, 2))])
    if record.output_map:
        frame.update(metadata())
        frame["top5_ids"] = [record.output_map.token(i) for i in ids]
        frame["top2_ids"] = frame["top5_ids"][:2]
    return frame


def compare(left: Record, right: Record) -> dict:
    """Compare one pair only, up to and including the first divergent choice."""
    a, _ = _arrays(left)
    b, _ = _arrays(right)
    shared = left.position == right.position and left.prefix_sha256 == right.prefix_sha256
    changes = [_relative(x, y) for x, y in zip(a, b)] if shared else None
    return dict(shared_prefix=shared, pass_relative_l2=changes)
