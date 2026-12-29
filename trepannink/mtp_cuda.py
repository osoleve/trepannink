"""CUDA DSpark for a verified Inkling-2-Mini release. One request at a time."""
import ctypes as C
from pathlib import Path
from threading import Lock

import numpy as np

from .engine import VOCAB, WIDTH
from .mtp import Proposer, _bf, _decode, _norm

MAX_CONTEXT = 8192


def _bits(x):
    return np.ascontiguousarray((_bf(x).view(np.uint32) >> 16).astype(np.uint16))


def _parts(model):
    """Packed in the same order as native/mtp/mtp.cu Layer and Weights."""
    for i in range(3):
        for name in ("dflare_norm", "input_layernorm", "post_attention_layernorm",
                     "self_attn.q_norm", "self_attn.k_norm", "self_attn.k_norm_ctx",
                     "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                     "self_attn.k_proj_ctx", "self_attn.v_proj_ctx", "self_attn.o_proj",
                     "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            yield model.weights[f"layers.{i}.{name}.weight"]
    yield model.weights["norm.weight"]
    yield _bits(model.alpha)
    for name in ("dflare_norm.weight", "rnn_proj.weight", "rnn_proj.bias", "markov_w1.weight"):
        yield model.weights["markov_head." + name]
    yield model.target["unembed.weight"]
    if model.folded is None:
        model.folded = model._fold()
    # These values have already been rounded to BF16 during folding.
    for item in model.folded:
        yield (item.view(np.uint32) >> 16).astype(np.uint16)


class GpuProposer:
    """Share a verified CPU reference to avoid hashing and folding twice."""

    def __init__(self, model: Proposer):
        self._lock = Lock()
        self._handle = C.c_void_p()
        self._model = model
        path = Path(__file__).resolve().parents[1] / "native/mtp/libinkmtp.so"
        lib = self._lib = C.CDLL(str(path))
        ptr = C.c_void_p
        lib.ink_mtp_open.argtypes = [C.POINTER(ptr), C.POINTER(ptr), C.POINTER(C.c_size_t),
                                     C.c_int, ptr]
        lib.ink_mtp_open.restype = C.c_char_p
        lib.ink_mtp_run.argtypes = [ptr, C.c_int, C.c_int, ptr, ptr, ptr]
        lib.ink_mtp_run.restype = C.c_char_p
        lib.ink_mtp_close.argtypes = [ptr]
        lib.ink_mtp_close.restype = None
        parts = list(_parts(model))
        pointers = (ptr * len(parts))(*(a.ctypes.data for a in parts))
        sizes = (C.c_size_t * len(parts))(*(a.nbytes for a in parts))
        freq = 1e6 ** (np.arange(64, dtype=np.float32) / 64)
        angle = np.arange(MAX_CONTEXT+8, dtype=np.float32)[:, None] / freq
        table = np.concatenate((np.cos(angle), np.sin(angle)), axis=1).astype(np.float32)
        error = lib.ink_mtp_open(C.byref(self._handle), pointers, sizes, len(parts), table.ctypes.data)
        if error:
            self.close()
            raise RuntimeError(error.decode())

    def close(self):
        with self._lock:
            if self._handle:
                self._lib.ink_mtp_close(self._handle)
                self._handle.value = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def propose(self, taps, anchor):
        if (not isinstance(anchor, (int, np.integer)) or not 0 <= anchor < VOCAB
                or not isinstance(taps, np.ndarray) or taps.ndim != 3
                or taps.shape[1:] != (4, WIDTH) or not 1 <= len(taps) <= MAX_CONTEXT
                or taps.dtype not in (np.float32, np.uint16)):
            raise ValueError("expected 1..8192 committed rows of four taps and a valid anchor")
        taps = np.ascontiguousarray(taps) if taps.dtype == np.uint16 else _bits(taps)
        if np.any((taps & 0x7f80) == 0x7f80):
            raise ValueError("nonfinite target state")
        target = self._model.target
        block = np.tile(self._model.weights["mask_embed"], (8, 1))
        block[0] = _bits(_norm(_decode(target["embed.weight"][anchor]),
                              _decode(target["embed_norm.weight"])))
        scores = np.empty((7, VOCAB), np.float32)
        with self._lock:
            if not self._handle:
                raise RuntimeError("draft is closed")
            error = self._lib.ink_mtp_run(self._handle, len(taps), anchor, taps.ctypes.data,
                                          block.ctypes.data, scores.ctypes.data)
            if error:
                raise RuntimeError(error.decode())
        if not np.isfinite(scores).all():
            raise ArithmeticError("nonfinite draft logits")
        return scores.argmax(axis=1), scores
