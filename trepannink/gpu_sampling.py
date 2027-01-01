"""Optional CUDA categorical sampler for captured FP32 logits. No hidden RNG."""
import ctypes as C
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

import numpy as np

from .engine import VOCAB
from .sampling import Settings


class _Decision(C.Structure):
    _fields_ = [("token", C.c_int), ("retained", C.c_int)]


class _Draw(C.Structure):
    _fields_ = [("temperature", C.c_double), ("top_p", C.c_double), ("uniform", C.c_double)]


class _Batch(C.Structure):
    _fields_ = [("handle", C.c_void_p), ("sample", C.c_void_p),
                ("small", C.c_int), ("hits", C.c_int),
                ("draws", _Draw * 4), ("choices", _Decision * 4)]


class GpuSampler:
    """Reusable single-device workspace. Close it or use as a context manager."""

    def __init__(self, *, small_nucleus=False):
        self._lock = Lock()
        self._handle = C.c_void_p()
        path = Path(__file__).resolve().parents[1] / "native/sampler/libinksampler.so"
        lib = self._lib = C.CDLL(str(path))
        lib.ink_sampler_open.argtypes = [C.POINTER(C.c_void_p)]
        lib.ink_sampler_open.restype = C.c_char_p
        lib.ink_sampler_close.argtypes = [C.c_void_p]
        lib.ink_sampler_close.restype = None
        lib.ink_sample.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_double,
                                   C.c_double, C.c_double, C.POINTER(_Decision)]
        lib.ink_sample.restype = C.c_char_p
        self._small = small_nucleus
        self._lanes = getattr(lib, "ink_sample_lanes", None)
        self.hits = 0
        if small_nucleus:
            if not hasattr(lib, "ink_sample_small"):
                raise RuntimeError("Rebuild native/sampler for --small-nucleus")
            lib.ink_sample_small.argtypes = lib.ink_sample.argtypes + [C.POINTER(C.c_int)]
            lib.ink_sample_small.restype = C.c_char_p
        error = lib.ink_sampler_open(C.byref(self._handle))
        if error:
            self.close()
            raise RuntimeError(error.decode())

    def close(self):
        with self._lock:
            if self._handle:
                self._lib.ink_sampler_close(self._handle)
                self._handle.value = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @contextmanager
    def _batch(self, draws):
        """Keep the workspace and its CUDA callback alive through completion."""
        with self._lock:
            if not self._handle:
                raise RuntimeError("sampler is closed")
            batch = _Batch(self._handle, C.cast(self._lanes, C.c_void_p), self._small)
            for i, (settings, u) in enumerate(draws):
                batch.draws[i] = _Draw(settings.temperature, settings.top_p, u)
            yield batch
            self.hits += batch.hits

    def __call__(self, scores: np.ndarray, uniform: float, settings: Settings):
        """Return (token, retained support size) without mutating scores."""
        uniform = float(uniform)
        if (not 0 <= uniform < 1 or not isinstance(scores, np.ndarray)
                or scores.dtype != np.float32 or scores.ndim != 1
                or not 1 <= scores.size <= VOCAB or not np.isfinite(scores).all()):
            raise ValueError("expected finite FP32 logits and a uniform in [0,1)")
        return self._sample_verified(scores, uniform, settings)

    def _sample_verified(self, scores, uniform, settings):
        """Internal path for immutable scores already checked by the decoder."""
        with self._lock:
            if not self._handle:
                raise RuntimeError("sampler is closed")
            if settings.temperature == 0:
                return int(scores.argmax()), 1
            scores = np.ascontiguousarray(scores)
            result = _Decision()
            args = (self._handle, scores.ctypes.data, scores.size, settings.temperature,
                    settings.top_p, uniform, C.byref(result))
            if self._small:
                hit = C.c_int()
                error = self._lib.ink_sample_small(*args, C.byref(hit))
                self.hits += hit.value
            else:
                error = self._lib.ink_sample(*args)
            if error:
                raise RuntimeError(error.decode())
            return result.token, result.retained
