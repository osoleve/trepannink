"""Offline NumPy reference for the Inkling-2-Mini release DSpark draft.

Taps have shape [committed positions, 4, 2304], in visit order 5,23,41,48.
The first three are raw partial residuals BEFORE the visit, the fourth is
the target final normalized output. The anchor is the next target token,
not included in taps. Only the target can authorize a proposed token.
"""
import json
from pathlib import Path
import struct

import numpy as np

from .engine import VOCAB, WIDTH
from .loop import _digest, _verify_checkpoint, _SHARD

_CONFIG = "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"
_MTP = "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2"
VISITS = (5, 23, 41, 48)


def _weights(path, prefix=""):
    with path.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(size))
    return {key[len(prefix):]: np.memmap(path, "<u2", "r",
                                         8 + size + entry["data_offsets"][0],
                                         tuple(entry["shape"]))
            for key, entry in header.items()
            if key.startswith(prefix) and entry.get("dtype") == "BF16"
            and (not prefix or key[len(prefix):] in
                 {"embed.weight", "embed_norm.weight", "unembed.weight"})}


def _decode(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _bf(x):
    """BF16 round-to-nearest-even represented in float32."""
    u = np.asarray(x, np.float32).view(np.uint32)
    rounded = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000
    # Preserve NaNs, including payloads which would round to signed zero.
    return np.where((u & 0x7fffffff) > 0x7f800000, u, rounded).view(np.float32)


def _norm(x, gamma):
    return _bf(x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-6) * gamma)


def _softmax(x):
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def _rope(x, start):
    half = x.shape[-1] // 2
    positions = np.arange(start, start + len(x), dtype=np.float32)
    angle = positions[:, None, None] / 1e6**(np.arange(half, dtype=np.float32) / half)
    a, b = np.split(x, 2, axis=-1)
    c, s = np.cos(angle), np.sin(angle)
    return _bf(np.concatenate((a*c - b*s, b*c + a*s), axis=-1))


def _attention(q, k, v):
    # Eight KV heads with three adjacent query heads each. All eight block
    # positions attend bidirectionally, including the anchor.
    query = q.reshape(len(q), 8, 3, 128).transpose(1, 0, 2, 3).reshape(8, -1, 128)
    logits = query @ k.transpose(1, 2, 0) * (128 ** -.5)
    y = _softmax(logits) @ v.transpose(1, 0, 2)
    return _bf(y.reshape(8, len(q), 3, 128).transpose(1, 0, 2, 3).reshape(len(q), -1))


def _gate(raw, state):
    gate, candidate, output = np.split(_bf(raw), 3, axis=-1)
    gate = _bf(1 / (1 + np.exp(-gate)))
    update = _bf(_bf(1 - gate) * _bf(np.tanh(candidate)))
    return _bf(_bf(gate * state) + update), _bf(np.tanh(output))


class Proposer:
    """CPU research baseline. Recomputes context K/V on every call."""

    def __init__(self, root):
        root = Path(root)
        draft = root / "mtp.safetensors"
        if _digest(root / "config.json") != _CONFIG or _digest(draft) != _MTP:
            raise ValueError("expected the Inkling-2-Mini release and matching draft")
        _verify_checkpoint(root)
        self.target = _weights(root / _SHARD, "model.llm.")
        self.weights = _weights(draft)
        self.alpha = _bf(_softmax(_decode(self.weights["fuse_weight"])))
        self.folded = None

    def _fold(self):
        # Reference folds the recurrent correction through the shared head
        # once in FP64, then rounds the derived weights and bias to BF16.
        projection = self._w("markov_head.hidden_out").astype(np.float64)
        bias = _decode(self.weights["markov_head.hidden_out.bias"]).astype(np.float64)
        w = np.empty((VOCAB, projection.shape[1]), np.float32)
        b = np.empty(VOCAB, np.float32)
        for start in range(0, VOCAB, 4096):
            rows = slice(start, min(start + 4096, VOCAB))
            head = _decode(self.target["unembed.weight"][rows]).astype(np.float64)
            w[rows] = _bf(head @ projection)
            b[rows] = _bf(head @ bias)
        return w, b

    def _w(self, name):
        return _decode(self.weights[name + ".weight"])

    def _mix(self, taps, i, prefix):
        x = (taps * self.alpha[i, :, None]).sum(axis=1)
        return _norm(x, self._w(prefix + ".dflare_norm"))

    def _layer(self, taps, i, residual, x):
        prefix = f"layers.{i}"
        attn = prefix + ".self_attn."
        start = max(0, len(taps) - 1024) if i in (0, 2) else 0
        ctx = self._mix(taps[start:], i, prefix)

        def project(source, key):
            return _bf(source @ self._w(attn + key).T).reshape(len(source), -1, 128)

        def rotate(source, kind, suffix, position):
            y = project(source, kind + "_proj" + suffix)
            return _rope(_norm(y, self._w(attn + kind + "_norm" + suffix)), position)

        q = rotate(x, "q", "", len(taps))
        k = np.concatenate((rotate(ctx, "k", "_ctx", start), rotate(x, "k", "", len(taps))))
        v = np.concatenate((project(ctx, "v_proj_ctx"), project(x, "v_proj")))
        y = residual + _bf(_attention(q, k, v) @ self._w(attn + "o_proj").T)
        x = _norm(y, self._w(prefix + ".post_attention_layernorm"))
        gate = _bf(x @ self._w(prefix + ".mlp.gate_proj").T)
        up = _bf(x @ self._w(prefix + ".mlp.up_proj").T)
        activated = _bf(gate / (1 + np.exp(-gate)) * up)
        return _bf(y) + _bf(activated @ self._w(prefix + ".mlp.down_proj").T)

    def _logits(self, hidden, last, anchor):
        base = np.empty((7, VOCAB), np.float32)
        for start in range(0, VOCAB, 4096):
            rows = slice(start, min(start + 4096, VOCAB))
            base[:, rows] = _bf(hidden @ _decode(self.target["unembed.weight"][rows]).T)
        if self.folded is None:
            self.folded = self._fold()
        weight, bias = self.folded
        rnn = self._w("markov_head.rnn_proj")
        f = self._mix(last, 3, "markov_head")
        joint = np.concatenate((hidden, np.broadcast_to(f, hidden.shape)), axis=1)
        context = joint @ rnn[:, 512:].T + _decode(self.weights["markov_head.rnn_proj.bias"])
        state = np.zeros(256, np.float32)
        prev = anchor
        for i, row in enumerate(context):
            token = _decode(self.weights["markov_head.markov_w1.weight"][prev])
            state, latent = _gate(row + rnn[:, :512] @ np.concatenate((state, token)), state)
            correction = _bf(weight @ latent + bias)
            base[i] = _bf(30 * np.tanh(_bf(base[i] + correction) / 30))
            prev = int(base[i].argmax())
        if not np.isfinite(base).all():
            raise ArithmeticError("nonfinite draft logits")
        return base

    def propose(self, taps, anchor):
        """Return seven greedy IDs and their [7, VOCAB] conditional scores."""
        if (not isinstance(anchor, (int, np.integer)) or not 0 <= anchor < VOCAB
                or not isinstance(taps, np.ndarray) or taps.ndim != 3
                or taps.shape[1:] != (4, WIDTH) or not 1 <= len(taps) <= 1048576-8
                or taps.dtype not in (np.float32, np.uint16)):
            raise ValueError("expected committed FP32 or BF16-bit taps and a valid anchor")
        taps = _decode(taps) if taps.dtype == np.uint16 else _bf(taps)
        if not np.isfinite(taps).all():
            raise ValueError("nonfinite target state")
        x = np.tile(_decode(self.weights["mask_embed"]), (8, 1))
        x[0] = _norm(_decode(self.target["embed.weight"][anchor]),
                     _decode(self.target["embed_norm.weight"]))
        for i in range(3):
            normalized = _norm(x, self._w(f"layers.{i}.input_layernorm"))
            x = self._layer(taps, i, _bf(x), normalized)
        hidden = _norm(x[1:], self._w("norm"))
        logits = self._logits(hidden, taps[-1:], anchor)
        return logits.argmax(axis=1), logits


def debug_taps(states):
    """Extract one committed row from Decoder.step(..., debug=True)."""
    if states.shape != (338, WIDTH) or states.dtype != np.uint16:
        raise ValueError("expected the native debug state layout")
    # Each visit writes seven rows, the last is the next partial. None
    # of these three visits is a loop restart. Row 337 follows final norm.
    return states[[7*5, 7*23, 7*41, 337]]
