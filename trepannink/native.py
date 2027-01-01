"""Single-stream native recurrent decoder. No PyTorch or Transformers imports."""
import ctypes as C
import hashlib
import json
import random
import struct
from pathlib import Path

import numpy as np

from .engine import Record, ROW_BYTES, VOCAB, WIDTH, row_bytes
from .output import Ink88591
from .loop import _SHARD, _verify_checkpoint
from .sampling import Settings

# Kernel strides depend on the exact shape, packing, and dtype of every
# text tensor. Hash the sorted schema separately from the checkpoint values.
_SCHEMA = "61c2ca892218790e08918d6f086f5e45fe43e657c1f2714af7e9d0e87ada7ed3"
ROUTE = np.dtype([("corrected", "<f4", 128), ("id", "<i4", 8), ("weight", "<f4", 8)])


def route_margins(routes):
    """Check the observed top eight, including ties, and return eighth minus ninth."""
    if routes.shape != (48,) or routes.dtype != ROUTE:
        raise ValueError("wrong route array")
    scores, weights = routes["corrected"], routes["weight"]
    order = np.argsort(-scores, axis=-1, kind="stable")
    if (not np.isfinite(scores).all() or not np.isfinite(weights).all()
            or (weights < 0).any() or not np.allclose(weights.sum(axis=1), 8., rtol=1e-5)
            or not np.array_equal(np.sort(order[:, :8], axis=1), routes["id"])):
        raise ValueError("inconsistent expert selection")
    ranks = np.take_along_axis(scores, order, axis=1)
    return ranks[:, 7]-ranks[:, 8]


class _Tensor(C.Structure):
    _fields_ = [("key", C.c_char_p), ("offset", C.c_uint64), ("length", C.c_uint64)]


def _table(f):
    n, = struct.unpack("<Q", f.read(8))
    if not 1 <= n <= 8 << 20:
        raise ValueError("unexpected header length")
    info = json.loads(f.read(n))
    table = []
    schema = []
    for name, item in info.items():
        if name.startswith("model.llm."):
            start, end = item["data_offsets"]
            schema.append((name, item["dtype"], item["shape"], end-start))
            table.append(_Tensor(name.encode("ascii"), 8+n+start, end-start))
    encoded = json.dumps(sorted(schema), separators=(",", ":")).encode("ascii")
    if len(table) != 822 or hashlib.sha256(encoded).hexdigest() != _SCHEMA:
        raise ValueError("unrecognized text tensor layout")
    return (_Tensor * len(table))(*table)


def library_path(ink_8859_1=False):
    name = "libtrepannink_ink88591.so" if ink_8859_1 else "libtrepannink.so"
    return Path(__file__).resolve().parents[1]/"native/decode"/name


def _library(ink_8859_1=False):
    path = library_path(ink_8859_1)
    if ink_8859_1 and not path.is_file():
        raise RuntimeError("Build the experimental decoder with make -C native/decode ink-8859-1")
    lib = C.CDLL(str(path))
    ptr, integer, u64 = C.c_void_p, C.c_int, C.c_uint64
    op = lib.ink_open_8859_1 if ink_8859_1 else lib.ink_open
    op.argtypes = [integer, C.POINTER(_Tensor), C.c_size_t, integer, integer]
    if ink_8859_1:
        op.argtypes += [ptr, C.c_size_t]
    op.restype = ptr
    try:
        lib.ink_fp32_head.argtypes = [ptr]
        lib.ink_queue_prompt.argtypes = [ptr, ptr, integer, u64, integer]
        lib.ink_step_patched.argtypes = [ptr, integer, u64, u64, ptr, ptr, ptr, ptr, ptr, u64]
    except AttributeError as exc:
        raise RuntimeError("Rebuild native/decode for prompt prediction, head precision and MLP replay") from exc
    if hasattr(lib, "ink_tensor_prefill"):
        lib.ink_tensor_prefill.argtypes = [ptr]
    if hasattr(lib, "ink_nvfp4_prefill"):
        lib.ink_nvfp4_prefill.argtypes = [ptr]
    if hasattr(lib, "ink_compact_decode"):
        lib.ink_compact_decode.argtypes = [ptr]
    if hasattr(lib, "ink_partial_tiles"):
        lib.ink_partial_tiles.argtypes = [ptr]
    if hasattr(lib, "ink_linear_continuations"):
        lib.ink_linear_continuations.argtypes = [ptr]
    if hasattr(lib, "ink_queue_aligned"):
        lib.ink_queue_aligned.argtypes = [ptr, ptr, integer, u64]
    lib.ink_close.argtypes = [ptr]
    lib.ink_close.restype = None
    lib.ink_failure.argtypes = []
    lib.ink_failure.restype = C.c_char_p
    lib.ink_prepare_device.argtypes = []
    lib.ink_reset.argtypes = [ptr]
    lib.ink_save_prefix.argtypes = [ptr]
    lib.ink_restore_prefix.argtypes = [ptr]
    lib.ink_profile.argtypes = [ptr, ptr]
    lib.ink_step.argtypes = [ptr, integer, u64, u64, ptr, ptr, ptr, ptr]
    lib.ink_step_routes.argtypes = lib.ink_step.argtypes + [ptr]
    lib.ink_pair.argtypes = [ptr, integer, integer, u64, u64, ptr, ptr]
    if hasattr(lib, "ink_prefill"):
        lib.ink_prefill.argtypes = [ptr, ptr, integer]
    if hasattr(lib, "ink_input_embedding"):
        lib.ink_input_embedding.argtypes = [ptr, ptr]
    lib.ink_last_taps.argtypes = [ptr, integer, ptr]
    lib.ink_edit.argtypes = [ptr, integer, ptr]
    lib.ink_queue.argtypes = [ptr, integer, u64, u64]
    lib.ink_read.argtypes = [ptr, u64, u64, ptr, ptr]
    lib.ink_discard.argtypes = [ptr]
    return lib


def select(scores, u, settings):
    """CPU sampler for serial native replay. Equal logits prefer the lower ID."""
    if not 0 <= u < 1 or scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("expected finite logits and one uniform draw")
    if settings.temperature == 0:
        return int(scores.argmax()), 1
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order].astype(np.float64)
    cdf = np.cumsum(np.exp((ordered-ordered[0])/settings.temperature))
    cdf /= cdf[-1]
    n = len(cdf) if settings.top_p == 1 else int(cdf.searchsorted(settings.top_p)) + 1
    cdf = cdf[:n] / cdf[n-1]
    return int(order[cdf.searchsorted(u, side="right")]), n


class _Lookup:
    """Predict only from previously observed continuations of the same suffix."""
    def __init__(self, ids):
        self.last = ()
        self.followers = {}
        for token in ids:
            self.push(token)

    def push(self, token):
        for n in range(2, len(self.last)+1):
            self.followers[self.last[-n:]] = token
        self.last = (*self.last[-4:], token)

    def guess(self):
        for n in range(len(self.last), 1, -1):
            known = self.followers.get(self.last[-n:])
            if known is not None:
                return known
        return None


class Decoder:
    """One owner and one request at a time. Reset before reusing a cache."""
    prefill_window = None
    mma_attention = False

    output_map = None
    row_bytes = ROW_BYTES

    def __init__(self, path, capacity, *, graph=True, profile=False, hf_scales=False,
                 paired_prefill=True, packing="both", block_prefill=False, mapped_weights=False,
                 release_file_cache=False, head_dtype='bfloat16', prefill_window=None,
                 mma_attention=False, nvfp4_prefill=False, row_major_experts=False,
                 compact_decode=False, partial_tiles=False, linear_continuations=False, ink_8859_1=False):
        if type(capacity) is not int or not 0 < capacity <= 65536:
            raise ValueError("invalid context size")
        self.capacity = capacity
        modes = {"none": 0, "head": 8, "attention": 16, "both": 24}
        if packing not in modes:
            raise ValueError("unknown packing mode")
        if mapped_weights:
            raise ValueError("Direct file mapping retired due to inconsistent cold traces. "
                             "Use copied weights with release_file_cache=True if needed.")
        if head_dtype not in ("bfloat16", "float32"):
            raise ValueError("expected bfloat16 or float32 output head")
        self.head_dtype = head_dtype
        self.packing = packing
        self.paired_prefill = paired_prefill
        self.block_prefill = block_prefill
        windows = (2048, 1024, 512, 256, 128, 64, 32)
        if prefill_window is not None and (type(prefill_window) is not int or prefill_window not in windows):
            raise ValueError("expected a power of two between 32 and 2048 for prefill window")
        if type(mma_attention) is not bool:
            raise ValueError("mma_attention must be a boolean")
        if type(nvfp4_prefill) is not bool or (nvfp4_prefill and not prefill_window):
            raise ValueError("NVFP4 prefill requires a tensor prefill window")
        if (prefill_window or mma_attention) and not block_prefill:
            raise ValueError("tensor-core prefill needs block_prefill")
        self.prefill_window = prefill_window
        self.mma_attention = mma_attention
        if type(row_major_experts) is not bool or (row_major_experts and not nvfp4_prefill):
            raise ValueError("row-major expert override requires NVFP4 prefill")
        if type(compact_decode) is not bool or (compact_decode and (not row_major_experts or capacity > 16384)):
            raise ValueError("compact decode requires row-major experts and capacity <= 16384")
        self.compact_decode = compact_decode
        if type(partial_tiles) is not bool or (partial_tiles and not (
                nvfp4_prefill and mma_attention and prefill_window > 32)):
            raise ValueError("partial tiles require wide NVFP4 prefill and tensor attention")
        self.partial_tiles = partial_tiles
        if type(linear_continuations) is not bool or (linear_continuations and not (
                partial_tiles and prefill_window >= 256)):
            raise ValueError("linear continuations require partial tiles and a window of at least 256")
        self.linear_continuations = linear_continuations
        self.row_major_experts = row_major_experts
        self.nvfp4_prefill = nvfp4_prefill
        root = Path(path).resolve(strict=True)
        if type(ink_8859_1) is not bool:
            raise ValueError("expected a boolean INK-8859-1 flag")
        self.lib = _library(True) if ink_8859_1 else _library()
        if partial_tiles and not hasattr(self.lib, "ink_partial_tiles"):
            raise RuntimeError("Rebuild native/decode for partial tiles")
        if linear_continuations and not hasattr(self.lib, "ink_linear_continuations"):
            raise RuntimeError("Rebuild native/decode for linear continuations")
        if compact_decode and not hasattr(self.lib, "ink_compact_decode"):
            raise RuntimeError("Rebuild native/decode for compact decode")
        if nvfp4_prefill and not hasattr(self.lib, "ink_nvfp4_prefill"):
            raise RuntimeError("Rebuild native/decode for NVFP4 prefill")
        if (prefill_window or mma_attention) and not hasattr(self.lib, "ink_tensor_prefill"):
            raise RuntimeError("Rebuild native/decode for tensor prefill")
        if release_file_cache:
            self._check(self.lib.ink_prepare_device())
        _verify_checkpoint(root)
        if ink_8859_1:
            self.output_map = Ink88591.from_tokenizer(root / "tokenizer.json")
            self.row_bytes = row_bytes(self.output_map)
        with (root / _SHARD).open("rb") as f:
            table = _table(f)
            flags = int(bool(graph)) + 2*int(bool(profile)) + 4*int(bool(hf_scales)) + modes[packing]
            if head_dtype == "float32":
                flags |= 128
            if prefill_window:
                flags |= 256 | (windows.index(prefill_window) << 10)
            if mma_attention:
                flags |= 512
            if nvfp4_prefill:
                flags |= 8192
            if row_major_experts:
                flags |= 16384
            if compact_decode:
                flags |= 32768
            if partial_tiles:
                flags |= 65536
            if linear_continuations:
                flags |= 131072
            if release_file_cache:
                flags |= 64
            args = (f.fileno(), table, len(table), capacity, flags)
            if ink_8859_1:
                ids = self.output_map.ids
                self.handle = self.lib.ink_open_8859_1(*args, ids.ctypes.data, len(ids))
            else:
                self.handle = self.lib.ink_open(*args)
        self._check(not self.handle)
        if linear_continuations and self.lib.ink_linear_continuations(self.handle) != 1:
            self.close()
            raise RuntimeError("native library did not enable linear continuations")
        if partial_tiles and self.lib.ink_partial_tiles(self.handle) != 1:
            self.close()
            raise RuntimeError("native library did not enable partial tiles")
        if compact_decode and self.lib.ink_compact_decode(self.handle) != 1:
            self.close()
            raise RuntimeError("native decoder did not enable compact decode")
        if nvfp4_prefill and self.lib.ink_nvfp4_prefill(self.handle) != 1 + int(row_major_experts):
            self.close()
            raise RuntimeError("native NVFP4 prefill mode mismatch")
        if self.lib.ink_fp32_head(self.handle) != int(head_dtype == "float32"):
            self.close()
            raise RuntimeError("native head precision mismatch")
        if ((prefill_window or mma_attention)
                and self.lib.ink_tensor_prefill(self.handle) != (prefill_window or 0) + int(mma_attention)):
            self.close()
            raise RuntimeError("native prefill mode mismatch")
        self._out = C.create_string_buffer(self.row_bytes)
        self._two = C.create_string_buffer(2*self.row_bytes)
        self._active = False
        self._prefix = None
        self._live = ()
        self.cached_tokens = 0

    def _check(self, error):
        if error:
            raise RuntimeError(self.lib.ink_failure().decode())

    def close(self):
        if self.handle:
            self.lib.ink_close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def reset(self):
        if self._active:
            raise RuntimeError("finish or close the previous trajectory")
        self._live = ()
        self._check(self.lib.ink_reset(self.handle))

    def save_prefix(self, ids):
        """Cache a common token prefix. Keep at least the decision token out."""
        ids = tuple(ids)
        if not ids or len(ids) >= self.capacity or any(type(t) is not int or not 0 <= t < VOCAB for t in ids):
            raise ValueError("expected valid prefix with room to continue")
        self.reset()
        self._prefix = None
        self._prefill(ids)
        self._check(self.lib.ink_save_prefix(self.handle))
        self._prefix = ids

    def timings(self):
        """Per-stage time in microseconds, including marker overhead."""
        stamps = np.empty(244, np.uint64)
        self._check(self.lib.ink_profile(self.handle, stamps.ctypes.data))
        us = np.diff(stamps)*.001
        return dict(embedding=us[0], layers=us[1:-2].reshape(48,5), final=us[-2], head=us[-1])

    def step(self, token, *, request=0, step=0, predict=True, debug=False, reference=None, edit=None,
             routes=None, mlp_overrides=None):
        """Consume one token. Supply np.empty(48, ROUTE) for an expert trace.

        mlp_overrides maps zero-based visits to finite 2304-element BF16
        vectors (uint16 bits). The override enters the post-MLP convolution.
        Debug states show the substituted output, routes show the original
        expert selection. Reset or restore before comparing another arm.
        """
        if self._active:
            raise RuntimeError("finish or close the previous trajectory")
        self._live = ()
        return self._step(token, request=request, step=step, predict=predict, debug=debug,
                          reference=reference, edit=edit, routes=routes, mlp_overrides=mlp_overrides)

    def _step(self, token, *, request=0, step=0, predict=True, debug=False, reference=None, edit=None,
              routes=None, mlp_overrides=None):
        if type(token) is not int or not 0 <= token < VOCAB:
            raise ValueError("invalid input ID")
        if any(type(i) is not int or not 0 <= i < 2**64 for i in (request, step)):
            raise ValueError("invalid request or step")
        shape = (338, WIDTH)
        if reference is not None and (reference.shape != shape or reference.dtype != np.uint16
                                      or not reference.flags.c_contiguous):
            raise ValueError("invalid teacher states")
        states = np.empty(shape, np.uint16) if debug else None
        if routes is not None and (not isinstance(routes, np.ndarray) or routes.shape != (48,)
                                   or routes.dtype != ROUTE or not routes.flags.c_contiguous
                                   or not routes.flags.writeable):
            raise ValueError("expected writable contiguous array of 48 routes")
        if mlp_overrides is not None:
            if (not isinstance(mlp_overrides, dict) or not mlp_overrides
                    or reference is not None or edit is not None):
                raise ValueError("expected a nonempty MLP override map without reference or edit")
            patches = np.zeros((48, WIDTH), dtype=np.uint16)
            mask = 0
            for visit, value in mlp_overrides.items():
                if (type(visit) is not int or not 0 <= visit < 48 or not isinstance(value, np.ndarray)
                        or value.shape != (WIDTH,) or value.dtype != np.uint16
                        or ((value & 0x7f80) == 0x7f80).any()):
                    raise ValueError("invalid MLP override visit or BF16 vector")
                patches[visit] = value
                mask |= 1 << visit
        if edit is not None:
            k, vector = edit
            v = np.ascontiguousarray(vector, dtype=np.float32)
            if (type(k) is not int or not 1 <= k <= 3 or v.shape != (WIDTH,)
                    or not np.isfinite(v).all() or reference is not None):
                raise ValueError("invalid endpoint edit")
            self._check(self.lib.ink_edit(self.handle, k, v.ctypes.data))
        chosen = C.c_uint32()
        args = (self.handle, token, request, step, self._out if predict else None,
                C.byref(chosen) if predict else None, states.ctypes.data if debug else None)
        trace = routes.ctypes.data if routes is not None else None
        if mlp_overrides is not None:
            self._check(self.lib.ink_step_patched(*args, trace, patches.ctypes.data, mask))
        else:
            self._check(self.lib.ink_step_routes(*args, reference.ctypes.data if reference is not None else None,
                                                 trace))
        if routes is not None:
            route_margins(routes)
        if not predict:
            return None, None, states
        return chosen.value, self._verified(chosen.value), states

    def _prefill(self, ids):
        start = 0
        if self.block_prefill and len(ids) >= 3:
            block = np.ascontiguousarray(ids, dtype=np.int32)
            self._check(self.lib.ink_prefill(self.handle, block.ctypes.data, len(block)))
            return
        if self.paired_prefill:
            for i in range(0, len(ids)-1, 2):
                count = self.lib.ink_pair(self.handle, ids[i], ids[i+1], 0, 0, None, None)
                self._check(count != 2)
                start += 2
        for token in ids[start:]:
            self._step(token, predict=False)

    def _ingest(self, ids, images, cancelled):
        # Bound disconnect latency even during a long prompt. A vision row is
        # consumed exactly once, without entering the text prefix cache.
        start = row = 0
        while start < len(ids):
            if cancelled and cancelled():
                raise ConnectionAbortedError("cancelled during prefill")
            end = min(start + (self.prefill_window or 32), len(ids))
            if images is not None and 200054 in ids[start:end]:
                end = ids.index(200054, start, end)
                self._prefill(ids[start:end])
                self._check(self.lib.ink_input_embedding(self.handle, images[row].ctypes.data))
                self._step(ids[end], predict=False)
                row += 1
                end += 1
            else:
                self._prefill(ids[start:end])
            start = end

    def _last_taps(self, count):
        if count not in (1, 2):
            raise ValueError("invalid tap count")
        taps = np.empty((count, 4, WIDTH), dtype=np.uint16)
        self._check(self.lib.ink_last_taps(self.handle, count, taps.ctypes.data))
        return taps

    def _verify_pair(self, token, guess, request, step):
        chosen = (C.c_uint32 * 2)()
        count = self.lib.ink_pair(self.handle, token, guess, request, step, self._two, chosen)
        self._check(count < 0)
        if count != 1 + (chosen[0] == guess):
            raise RuntimeError("wrong number of accepted decisions")
        return [(chosen[i], self._verified(chosen[i], self._two[i*self.row_bytes:(i+1)*self.row_bytes]))
                for i in range(count)]

    def _read_queued(self, request, step):
        chosen = C.c_uint32()
        self._check(self.lib.ink_read(self.handle, request, step, self._out, C.byref(chosen)))
        return chosen.value, self._verified(chosen.value)

    def _verified(self, token, payload=None):
        if payload is None:
            payload = self._out.raw
        scores = np.frombuffer(payload, "<f4", offset=3*WIDTH*2)
        vectors = np.frombuffer(payload, "<u2", count=3*WIDTH)
        if (not np.isfinite(scores).all() or ((vectors & 0x7f80) == 0x7f80).any()
                or (self.output_map.index(token) if self.output_map else token) != int(np.argmax(scores))):
            raise RuntimeError("nonfinite trace or incorrect greedy ID")
        return payload

    def can_save_aligned(self, length):
        """Can a fresh prompt save all but 64 tokens in a single forward pass?"""
        return bool(self.mma_attention and self.prefill_window and 128 <= length <= self.prefill_window
                    and length % 64 == 0 and hasattr(self.lib, "ink_queue_aligned"))

    def generate(self, ids, *, steps, seed=77, request=0, stop_ids=(200006,199999),
                 edit=None, intervention="none", settings=Settings(0,1), pipeline=False, reuse=False,
                 lookahead=False, sampler=None, incremental=False, cancelled=None,
                 image_embeddings=None, save_aligned=False):
        """edit(step) may return (1-based pass, additive vector). Queue only pure greedy runs."""
        ids = list(ids)
        if self._active:
            raise RuntimeError("finish or close the previous trajectory")
        if (not ids or any(type(t) is not int or not 0 <= t < VOCAB for t in ids)
                or type(steps) is not int or steps < 1 or len(ids)+steps-1 > self.capacity
                or len(ids)+steps > 65536 or type(seed) is not int
                or type(request) is not int or not 0 <= request < 2**64):
            raise ValueError("invalid generation length or IDs")
        if (pipeline or lookahead) and (edit is not None or settings.temperature):
            raise ValueError("pipeline and lookahead require unedited greedy selection")
        if pipeline and lookahead:
            raise ValueError("choose pipeline or lookahead")
        if save_aligned and (reuse or edit is not None or incremental or lookahead or cancelled is not None
                             or image_embeddings is not None or not self.can_save_aligned(len(ids))):
            raise ValueError("aligned prefix requires an independent wide prompt in one block")
        if incremental and (reuse or edit is not None or lookahead):
            raise ValueError("incremental cache requires an independent unedited stream")
        if image_embeddings is not None:
            if (not isinstance(image_embeddings, np.ndarray) or image_embeddings.dtype != np.uint16
                    or not image_embeddings.flags.c_contiguous or ids[-1] == 200054
                    or image_embeddings.shape != (ids.count(200054), WIDTH)
                    or not len(image_embeddings) or reuse
                    or ((image_embeddings & 0x7f80) == 0x7f80).any()):
                raise ValueError("invalid image embeddings")
            incremental = False
        if not intervention or (edit is None) != (intervention == "none"):
            raise ValueError("edited runs require an intervention label")
        start = 0
        live = getattr(self, "_live", ())
        self._live = ()
        self.cached_tokens = 0
        if incremental:
            if live and len(live) < len(ids) and tuple(ids[:len(live)]) == live:
                start = len(live)
            elif self._prefix and len(self._prefix) < len(ids) and tuple(ids[:len(self._prefix)]) == self._prefix:
                reuse = True
        if reuse:
            if (not self._prefix or len(self._prefix) >= len(ids)
                    or tuple(ids[:len(self._prefix)]) != self._prefix):
                raise ValueError("no matching prefix before the decision token")
            self._check(self.lib.ink_restore_prefix(self.handle))
            start = len(self._prefix)
        elif not start:
            self.reset()
        self.cached_tokens = start
        self._active = True
        try:
            # Group the decision token with its prompt tail. Explicit edits,
            # vision and lookahead need a separate step.
            tail = (len(ids)-start-1) % 32 + 1
            window = self.prefill_window
            if window and tail == 32:
                tail = (len(ids)-start-1) % window + 1
            fused = (self.block_prefill and tail >= 2 and edit is None
                     and image_embeddings is None and not lookahead)
            # A fork replays the last token through scalar decode. For the
            # opt-in math, form the snapshot on exactly that same boundary.
            if incremental and tail >= 9 and (window or self.mma_attention):
                fused = False
            end = len(ids) - (tail if fused else 1)
            if cancelled or image_embeddings is not None:
                self._ingest(ids[start:end], image_embeddings, cancelled)
            else:
                self._prefill(ids[start:end])
            if incremental and not fused and len(ids) > 1 and start != len(ids)-1:
                self._prefix = None
                self._check(self.lib.ink_save_prefix(self.handle))
                self._prefix = tuple(ids[:-1])
            token = ids[-1]
            prefix = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids))
            if image_embeddings is not None:
                # Distinct images share placeholder IDs. A media digest prevents
                # treating them as identical input histories in fork comparisons.
                prefix.update(b"\x00image-rows-v1\x00")
                prefix.update(image_embeddings.tobytes())
            rng = random.Random(seed)
            lookup = _Lookup(ids) if lookahead else None
            pending = None
            sent = 0
            history = []
            for i in range(steps):
                if cancelled and cancelled():
                    raise ConnectionAbortedError("cancelled during decode")
                if fused and i == 0:
                    block = np.ascontiguousarray(ids[end:], dtype=np.int32)
                    if incremental or save_aligned:
                        self._prefix = None
                    if save_aligned:
                        self._check(self.lib.ink_queue_aligned(self.handle, block.ctypes.data, tail, request))
                        self._prefix = tuple(ids[:-64])
                    else:
                        self._check(self.lib.ink_queue_prompt(self.handle, block.ctypes.data, tail,
                                                              request, int(incremental)))
                    if incremental:
                        self._prefix = tuple(ids[:-1])
                    sent = 1
                    if not pipeline:
                        try:
                            pending = self._read_queued(request, i)
                        finally:
                            self._check(self.lib.ink_discard(self.handle))
                if pending is not None:
                    token, payload = pending
                    pending = None
                elif lookahead and i+1 < steps and (guess := lookup.guess()) is not None:
                    accepted = self._verify_pair(token, guess, request, i)
                    token, payload = accepted[0]
                    if len(accepted) == 2:
                        pending = accepted[1]
                elif pipeline:
                    while sent < min(steps, i+3):
                        self._check(self.lib.ink_queue(self.handle, token if sent==0 else -1,
                                                       request, sent))
                        sent += 1
                    token, payload = self._read_queued(request, i)
                else:
                    token, payload, _ = self._step(token, request=request, step=i,
                                                   edit=None if edit is None else edit(i))
                u, retained = rng.random(), 1
                if settings.temperature:
                    token, retained = (sampler or select)(
                        np.frombuffer(payload, "<f4", offset=3*WIDTH*2), u, settings)
                    if self.output_map:
                        token = self.output_map.token(token)
                if incremental:
                    history.append(token)
                yield Record(request, i, len(ids)+i-1, prefix.hexdigest(), settings,
                             seed, u, token, payload, retained, intervention, "cuda", self.output_map)
                if token in stop_ids:
                    break
                if lookup:
                    lookup.push(token)
                prefix.update(struct.pack("<I", token))
            # Only cache the exact input history the device has consumed.
            # Queued predictions may have continued past a stop. In that case
            # reuse the prompt snapshot, never the speculative tail.
            if incremental and (not pipeline or sent == len(history)):
                self._live = tuple(ids + history[:-1])
        finally:
            self._active = False
            if pipeline and self.handle:
                self._check(self.lib.ink_discard(self.handle))
