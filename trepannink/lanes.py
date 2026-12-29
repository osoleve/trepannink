"""Exclusive two-stream mode for a fresh or reset native Decoder.

A single scheduler owns this object and its decoder until decoder.close().
Call step once per tick with either or both physical slots. Prefill and reset
never alter the other slot. The prefix includes consumed IDs only.

Construction allocates a second full-capacity cache. Slots remain bound to
distinct uint64 request IDs until reset or an explicit exact-prefix rebind.
Prediction step numbers must be consecutive within a binding. Prompt-only
steps consume tokens without advancing that counter.

    lanes = Lanes(decoder)
    lanes.prefill(0, prompt[:-1], request=12)  # for a multi-token prompt
    results = lanes.step({0: (prompt[-1], 12, 0, True), 1: (other[0], 13, 0, False)})
    greedy_id, payload = results[0]
    assert results[1] is None

The transport checks sequence, request, step and record shape. Python checks
finite values and greedy ID before returning an immutable payload. A failed
native operation or invalid trace retires both lanes. Close the decoder and
create a fresh instance before resuming. Input validation runs before launch
and may be retried.
"""
import ctypes as C
from threading import Lock

from .engine import ROW_BYTES, VOCAB


class _Slot(C.Structure):
    _fields_ = [("token", C.c_int32), ("selected", C.c_uint32), ("request", C.c_uint64),
                ("step", C.c_uint64), ("record", C.c_void_p)]


def _slot(slot):
    if type(slot) is not int or slot not in (0, 1):
        raise ValueError("expected slot 0 or 1")


def _u64(i):
    if type(i) is not int or not 0 <= i < 2**64:
        raise ValueError("expected uint64 request and step")


def _token(token):
    if type(token) is not int or not 0 <= token < VOCAB:
        raise ValueError("invalid token")


class Lanes:
    def __init__(self, decoder):
        if not decoder.handle or decoder._active or decoder._prefix is not None:
            raise RuntimeError("lanes require an idle decoder without a snapshot")
        self._decoder = decoder
        self._lock = Lock()
        self._failed = False
        self._buffers = [C.create_string_buffer(ROW_BYTES) for _ in range(2)]
        self._ids = [[], []]
        self._owner = [None, None]
        self._next = [None, None]
        lib = decoder.lib
        ptr = C.c_void_p
        lib.ink_lanes_enable.argtypes = [ptr]
        lib.ink_lane_reset.argtypes = [ptr, C.c_int]
        lib.ink_lane_prefill.argtypes = [ptr, C.c_int, C.POINTER(C.c_int32), C.c_int]
        lib.ink_lanes_step.argtypes = [ptr, C.POINTER(_Slot)]
        decoder._check(lib.ink_lanes_enable(decoder.handle))

    def _healthy(self):
        if self._failed or not self._decoder.handle:
            raise RuntimeError("closed or failed lane decoder")

    def _request(self, slot, request):
        _slot(slot)
        _u64(request)
        if self._owner[1-slot] == request:
            raise ValueError("request already bound to the other slot")

    def _check(self, slot, request, count):
        self._request(slot, request)
        if self._owner[slot] not in (None, request):
            raise ValueError("reset or explicitly rebind the slot first")
        if len(self._ids[slot]) + count > self._decoder.capacity:
            raise ValueError("lane capacity exceeded")

    def prefix(self, slot):
        with self._lock:
            self._healthy()
            _slot(slot)
            return tuple(self._ids[slot])

    def rebind(self, slot, ids, request):
        """Transfer an exact, nonempty consumed prefix to a new request."""
        with self._lock:
            self._healthy()
            self._request(slot, request)
            ids = list(ids)
            for token in ids:
                _token(token)
            if not ids or ids != self._ids[slot] or self._owner[slot] == request:
                raise ValueError("expected the entire existing prefix and a new request")
            self._owner[slot] = request
            self._next[slot] = None

    def reset(self, slot):
        with self._lock:
            self._healthy()
            _slot(slot)
            d = self._decoder
            self._failed = True
            d._check(d.lib.ink_lane_reset(d.handle, slot))
            self._ids[slot].clear()
            self._owner[slot] = self._next[slot] = None
            self._failed = False

    def prefill(self, slot, ids, request):
        """Consume a nonempty prompt segment without producing a decision."""
        with self._lock:
            self._healthy()
            ids = tuple(ids)
            self._check(slot, request, len(ids))
            if not ids:
                raise ValueError("empty lane prefill")
            for token in ids:
                _token(token)
            tokens = (C.c_int32 * len(ids))(*ids)
            d = self._decoder
            self._failed = True
            d._check(d.lib.ink_lane_prefill(d.handle, slot, tokens, len(ids)))
            self._owner[slot] = request
            self._ids[slot].extend(ids)
            self._failed = False

    def step(self, inputs):
        """Map slot -> (token, request, step, predict) to (greedy, bytes) or None."""
        with self._lock:
            self._healthy()
            if not isinstance(inputs, dict) or not 1 <= len(inputs) <= 2:
                raise ValueError("expected one or two lane inputs")
            slots = (_Slot * 2)(_Slot(-1), _Slot(-1))
            for slot, (token, request, step, predict) in inputs.items():
                self._check(slot, request, 1)
                _token(token)
                _u64(step)
                if type(predict) is not bool:
                    raise ValueError("expected a boolean prediction flag")
                if predict and self._next[slot] not in (None, step):
                    raise ValueError("nonconsecutive prediction step")
                output = C.addressof(self._buffers[slot]) if predict else None
                slots[slot] = _Slot(token, 0, request, step, output)
            if len(inputs) == 2 and slots[0].request == slots[1].request:
                raise ValueError("duplicate lane request")
            # Once the kernel may have advanced either cache, any failure,
            # including a corrupt trace, invalidates both host histories.
            self._failed = True
            d = self._decoder
            d._check(d.lib.ink_lanes_step(d.handle, slots))
            results = {}
            for slot, item in enumerate(slots):
                if item.token == -1:
                    continue
                if item.record:
                    payload = d._verified(item.selected, self._buffers[slot].raw)
                    results[slot] = (item.selected, payload)
                    self._next[slot] = item.step + 1
                else:
                    results[slot] = None
                self._owner[slot] = item.request
                self._ids[slot].append(item.token)
            self._failed = False
            return results
