"""One in-process research session per GPU. No HTTP, tool dispatch or network."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import random
import struct
import time

from .output import Ink88591
from .sampling import Settings, distribution

VOCAB = 200058
WIDTH = 2304
LAYERS = 3
ROW_BYTES = LAYERS * WIDTH * 2 + VOCAB * 4


def row_bytes(output_map):
    return ROW_BYTES if output_map is None else LAYERS*WIDTH*2 + 4*len(output_map.ids)


@dataclass(frozen=True)
class Record:
    request: int
    step: int
    position: int
    prefix_sha256: str
    settings: Settings
    seed: int
    uniform: float
    token: int
    payload: bytes
    retained: int
    intervention: str
    readout: str = "eager"
    output_map: Ink88591 | None = None

    def score_index(self, token):
        return token if self.output_map is None else self.output_map.index(token)

    def arrays(self):
        """Non-owning views of this immutable row. BF16 stored as raw bits."""
        import numpy as np
        if len(self.payload) != row_bytes(self.output_map):
            raise ValueError("wrong payload size")
        return (np.frombuffer(self.payload, "<u2", count=LAYERS*WIDTH).reshape(LAYERS,WIDTH),
                np.frombuffer(self.payload, "<f4", offset=2*LAYERS*WIDTH))


def capture(ring, trace, chosen, request, step):
    """Reference consumer copies into an owned record before releasing a slot."""
    import torch
    from native.transport import ALL
    h = trace.passes
    z = trace.logits
    if (not h.is_cuda or h.device != z.device or h.device != chosen.device
            or h.shape != (LAYERS,1,WIDTH) or h.dtype != torch.bfloat16
            or z.shape != (1,VOCAB) or z.dtype != torch.float32
            or not z.is_contiguous() or not h.is_contiguous()
            or chosen.numel() != 1 or chosen.dtype != torch.int32):
        raise ValueError("invalid native trace inputs")
    stream = torch.cuda.current_stream(h.device)
    if not ring.submit(request, step, ALL, VOCAB, *(s.data_ptr() for s in h),
                       z.data_ptr(), chosen.data_ptr(), stream.cuda_stream):
        raise RuntimeError("ring full with serial consumer")
    while (row := ring.peek()) is None:
        time.sleep(0)
    try:
        if (row.request_id,row.step,row.mask,row.vocab,row.bytes) != (request,step,ALL,VOCAB,ROW_BYTES):
            raise RuntimeError("missing or misattributed data")
        return row.sampled_id,ctypes.string_at(row.payload, row.bytes)
    finally:
        ring.release(row.sequence)


def generate(model, ids, *, request, steps, seed, ring, settings=Settings(), cached=True, readout="eager",
             edit=None, intervention="none", stop_ids=(200006,199999)):
    """Yield complete decision records, including the prefill's first prediction.

    The cache lives inside a single iterator. A cancelled iterator owns its cache
    until closed or collected. Use a fresh one for each fork.
    """
    import torch
    from .loop import forward
    ids = list(ids)
    if not ids or any(type(t) is not int or not 0 <= t < VOCAB for t in ids):
        raise ValueError("invalid token sequence")
    if type(steps) is not int or steps <= 0 or len(ids)+steps > 32768:
        raise ValueError("invalid study length")
    if type(seed) is not int or type(request) is not int or not 0 <= request < 2**64:
        raise ValueError("invalid seed or request")
    if (edit is None) != (intervention=="none") or not intervention:
        raise ValueError("edited runs require an intervention identity")
    if edit and not cached:
        raise ValueError("edits require a persistent within-request cache")
    head = None
    if readout == "cuda":
        from native.head import Head
        head = Head()
    elif readout != "eager":
        raise ValueError("unknown output head")
    cache = None
    if cached:
        from transformers.cache_utils import DynamicCache
        cache = DynamicCache(config=model.model.language_model.config)
    rng = random.Random(seed)
    prefix = hashlib.sha256(struct.pack(f"<{len(ids)}I",*ids))
    for step in range(steps):
        x = torch.tensor(ids[-1:] if step and cached else ids,device="cuda",dtype=torch.long)
        tr = forward(model, x, cache=cache, intervene=edit, head=head)
        u = rng.random()
        if settings.temperature:
            dist = distribution(tr.logits[0],settings)
            choice = dist.sample([u])
            retained = len(dist.ids)
        else:
            choice = tr.greedy if tr.greedy is not None else tr.logits.argmax(-1).int()
            retained = 1
        token,payload = capture(ring,tr,choice,request,step)
        if token >= VOCAB:
            raise RuntimeError("out of range token")
        yield Record(request,step,len(ids)-1,prefix.hexdigest(),settings,seed,u,
                     token,payload,retained,intervention,readout)
        if token in stop_ids:
            break
        ids.append(token)
        prefix.update(struct.pack("<I",token))
