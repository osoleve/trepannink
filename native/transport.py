"""Trepannink trace transport. CUDA pointers are integer addresses, never copied here."""

import ctypes as C
from operator import index
from pathlib import Path

STATE0, STATE1, STATE2, LOGITS, ALL = 1, 2, 4, 8, 15
_PTR, _U32, _U64 = C.c_void_p, C.c_uint32, C.c_uint64


class View(C.Structure):
    """The host address in payload expires on release. bytes excludes sampled_id."""

    _fields_ = [
        ("sequence", _U64), ("request_id", _U64), ("step", _U64),
        ("mask", _U32), ("vocab", _U32), ("bytes", _U32), ("sampled_id", _U32),
        ("payload", _PTR),
    ]


def _load(path):
    lib = C.CDLL(str(path))
    lib.ink_create.argtypes = [C.POINTER(_PTR), _U32, _U32]
    lib.ink_submit.argtypes = [_PTR, _U64, _U64, _U32, _U32] + [_PTR] * 6
    lib.ink_peek.argtypes = [_PTR, C.POINTER(View)]
    lib.ink_release.argtypes = [_PTR, _U64]
    lib.ink_destroy.argtypes = [_PTR]
    lib.ink_error.argtypes = [C.c_int]
    lib.ink_error.restype = C.c_char_p
    return lib


def _uint(value, bits):
    value = index(value)
    if not 0 <= value < (1 << bits):
        raise ValueError(f"{value} outside uint{bits} range")
    return value


class Ring:
    """Use one submitter and one reader on the creating CUDA device. Close explicitly."""

    def __init__(self, slots=8, max_vocab=200058, library=None):
        self._lib = _load(library or Path(__file__).with_name("libinktrace.so"))
        self._ring = _PTR()
        self._check(self._lib.ink_create(
            C.byref(self._ring), _uint(slots, 32), _uint(max_vocab, 32)))

    def _check(self, status):
        if status < 0:
            raise RuntimeError(self._lib.ink_error(status).decode(), status)
        return status == 0

    def submit(self, request_id, step, mask, vocab, state0, state1, state2,
               logits, sampled_id, stream=None):
        """Return False on full. Keep CUDA inputs alive through stream completion."""
        return self._check(self._lib.ink_submit(
            self._ring, _uint(request_id, 64), _uint(step, 64),
            _uint(mask, 32), _uint(vocab, 32), state0, state1, state2,
            logits, sampled_id, stream))

    def peek(self):
        """Borrow the oldest complete record, or return None when empty or pending."""
        view = View()
        if self._check(self._lib.ink_peek(self._ring, C.byref(view))):
            return view
        return None

    def release(self, sequence):
        """Allow the producer to overwrite this record."""
        self._check(self._lib.ink_release(self._ring, _uint(sequence, 64)))

    def close(self):
        """Requires no concurrent calls. An unread record keeps the ring open."""
        if self._ring:
            if not self._check(self._lib.ink_destroy(self._ring)):
                raise RuntimeError("drain the ring before closing")
            self._ring = _PTR()
