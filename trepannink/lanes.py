"""Exclusive two- or four-stream mode for a fresh or reset native Decoder.

A single scheduler owns this object and its decoder until decoder.close().
Call step once per tick with any nonempty subset of physical slots. Prefill and reset
never alter another slot. The prefix includes consumed IDs only.

Construction allocates one full-capacity cache per additional slot. Slots remain bound to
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
native operation or invalid trace retires all lanes. Close the decoder and
create a fresh instance before resuming. Input validation runs before launch
and may be retried.
"""
import ctypes as C
from threading import Lock

from .engine import VOCAB
from .gpu_sampling import _Batch


class _Slot(C.Structure):
    _fields_ = [("token", C.c_int32), ("selected", C.c_uint32), ("request", C.c_uint64),
                ("step", C.c_uint64), ("record", C.c_void_p)]


def _u64(i):
    if type(i) is not int or not 0 <= i < 2**64:
        raise ValueError("expected uint64 request and step")


def _token(token):
    if type(token) is not int or not 0 <= token < VOCAB:
        raise ValueError("invalid token")


class Lanes:
    def __init__(self, decoder, width=2):
        if type(width) is not int or width not in (2, 4):
            raise ValueError("expected two or four lanes")
        self.width = width
        if not decoder.handle or decoder._active or decoder._prefix is not None:
            raise RuntimeError("lanes require an idle decoder without a snapshot")
        self._decoder = decoder
        self._lock = Lock()
        self._failed = False
        self._ids = [[] for _ in range(width)]
        self._saved = [[()] * width for _ in range(2)]
        self._owner = [None] * width
        self._next = [None] * width
        lib = decoder.lib
        ptr = C.c_void_p
        if width == 4 and not (hasattr(lib, "ink_four_enable") and hasattr(lib, "ink_lane_fork")):
            raise RuntimeError("Rebuild native/decode for four lanes with fork checkpoints")
        enable = lib.ink_four_enable if width == 4 else lib.ink_lanes_enable
        self._step = lib.ink_four_step if width == 4 else lib.ink_lanes_step
        self._borrow = width == 4 and hasattr(lib, "ink_four_begin")
        self.device_sampling = self._borrow and hasattr(lib, "ink_four_sample")
        if self.device_sampling:
            lib.ink_four_sample.argtypes = [ptr, C.POINTER(_Slot), C.POINTER(_Batch)]
        self.feedback = self.device_sampling and hasattr(lib, "ink_four_ahead")
        if self.feedback:
            lib.ink_four_ahead.argtypes = [ptr]
            lib.ink_four_cancel.argtypes = [ptr]
            lib.ink_four_feedback_counts.argtypes = [ptr, C.POINTER(C.c_uint64)]
        if self._borrow:
            self._step = lib.ink_four_begin
            lib.ink_four_peek.argtypes = [ptr, C.POINTER(_Slot)]
            lib.ink_four_release.argtypes = [ptr]
        else:
            self._buffers = [C.create_string_buffer(decoder.row_bytes) for _ in range(width)]
        enable.argtypes = [ptr]
        if hasattr(lib, "ink_lane_snapshot"):
            lib.ink_lane_snapshot.argtypes = [ptr, C.c_int, C.c_int]
        if hasattr(lib, "ink_lane_fork"):
            lib.ink_lane_fork.argtypes = [ptr, C.c_int, C.c_int]
        lib.ink_lane_reset.argtypes = [ptr, C.c_int]
        lib.ink_lane_prefill.argtypes = [ptr, C.c_int, C.POINTER(C.c_int32), C.c_int]
        self._step.argtypes = [ptr, C.POINTER(_Slot)]
        decoder._check(enable(decoder.handle))

    def _slot(self, slot):
        if type(slot) is not int or not 0 <= slot < self.width:
            raise ValueError("invalid lane index")

    def _healthy(self):
        if self._failed or not self._decoder.handle:
            raise RuntimeError("closed or failed lane decoder")

    def _request(self, slot, request):
        self._slot(slot)
        _u64(request)
        if any(other == request and i != slot for i, other in enumerate(self._owner)):
            raise ValueError("request already bound to another slot")

    def _check(self, slot, request, count):
        self._request(slot, request)
        if self._owner[slot] not in (None, request):
            raise ValueError("reset or explicitly rebind the slot first")
        if len(self._ids[slot]) + count > self._decoder.capacity:
            raise ValueError("lane capacity exceeded")

    def prefix(self, slot):
        with self._lock:
            self._healthy()
            self._slot(slot)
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

    def saved(self, slot, *, fork=False):
        with self._lock:
            self._healthy()
            self._slot(slot)
            return self._saved[bool(fork)][slot]

    def checkpoint(self, slot, *, fork=False):
        """Preserve the consumed prompt even if a later sampled reply diverges."""
        with self._lock:
            self._healthy()
            self._slot(slot)
            if not 0 < len(self._ids[slot]) < self._decoder.capacity:
                raise ValueError("invalid prefix length")
            d = self._decoder
            self._failed = True
            snapshot = d.lib.ink_lane_fork if fork else d.lib.ink_lane_snapshot
            d._check(snapshot(d.handle, slot, 1))
            self._saved[bool(fork)][slot] = tuple(self._ids[slot])
            self._failed = False

    def restore(self, slot, request, *, fork=False):
        with self._lock:
            self._healthy()
            self._request(slot, request)
            saved = self._saved[bool(fork)][slot]
            if not saved or self._owner[slot] == request:
                raise ValueError("expected a saved prefix and a new request")
            d = self._decoder
            self._failed = True
            snapshot = d.lib.ink_lane_fork if fork else d.lib.ink_lane_snapshot
            d._check(snapshot(d.handle, slot, 0))
            self._ids[slot] = list(saved)
            if len(self._saved[not fork][slot]) > len(saved):
                self._saved[not fork][slot] = ()
            self._owner[slot] = request
            self._next[slot] = None
            self._failed = False

    def reset(self, slot):
        with self._lock:
            self._healthy()
            self._slot(slot)
            d = self._decoder
            self._failed = True
            d._check(d.lib.ink_lane_reset(d.handle, slot))
            self._ids[slot].clear()
            self._saved[0][slot] = self._saved[1][slot] = ()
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

    def feedback_counts(self):
        """Cumulative forward counts, including any warm-up requests."""
        with self._lock:
            self._healthy()
            counts = (C.c_uint64 * 3)()
            if self.feedback:
                d = self._decoder
                d._check(d.lib.ink_four_feedback_counts(d.handle, counts))
            return dict(zip(("launched", "committed", "cancelled"), counts))

    def cancel_ahead(self):
        """Drain and undo any uncommitted forward without changing the logical prefix."""
        with self._lock:
            self._healthy()
            if self.feedback:
                self._failed = True
                d = self._decoder
                d._check(d.lib.ink_four_cancel(d.handle))
                self._failed = False

    def step(self, inputs, *, sampling=None, advance=None):
        """Map slot -> (token, request, step, predict) to (greedy, bytes) or None.

        The scheduler may pass a locked sampler batch in physical slot
        order and a callback deciding whether to queue the next forward
        after sampling. No new prefix is exposed by that extra launch.
        """
        with self._lock:
            self._healthy()
            if not isinstance(inputs, dict) or not 1 <= len(inputs) <= self.width:
                raise ValueError("invalid lane batch size")
            slots = (_Slot * self.width)(*(_Slot(-1) for _ in range(self.width)))
            for slot, (token, request, step, predict) in inputs.items():
                self._check(slot, request, 1)
                _token(token)
                _u64(step)
                if type(predict) is not bool:
                    raise ValueError("expected a boolean prediction flag")
                if predict and self._next[slot] not in (None, step):
                    raise ValueError("nonconsecutive prediction step")
                output = None
                if predict:
                    output = C.addressof(slots) if self._borrow else C.addressof(self._buffers[slot])
                slots[slot] = _Slot(token, 0, request, step, output)
            if len({slots[i].request for i in inputs}) != len(inputs):
                raise ValueError("duplicate lane request")
            if sampling is not None and (not self.device_sampling or not isinstance(sampling, _Batch)
                                         or not all(slots[i].record for i in inputs)):
                raise ValueError("device sampling requires all active slots to predict")
            if advance is not None and (not callable(advance) or sampling is None or not self.feedback):
                raise ValueError("feedback requires four-lane device sampling")
            # Once the kernel may have advanced a cache, any failure,
            # including a corrupt trace, invalidates all host histories.
            self._failed = True
            d = self._decoder
            if sampling is not None:
                d._check(d.lib.ink_four_sample(d.handle, slots, C.byref(sampling)))
                if advance is not None and advance():
                    d._check(d.lib.ink_four_ahead(d.handle))
            else:
                d._check(self._step(d.handle, slots))
            results = {}
            for slot, item in enumerate(slots):
                if item.token == -1:
                    continue
                if item.record:
                    if self._borrow:
                        d._check(d.lib.ink_four_peek(d.handle, C.byref(item)))
                        try:
                            payload = C.string_at(item.record, d.row_bytes)
                        finally:
                            d._check(d.lib.ink_four_release(d.handle))
                    else:
                        payload = self._buffers[slot].raw
                    payload = d._verified(item.selected, payload)
                    results[slot] = (item.selected, payload)
                    self._next[slot] = item.step + 1
                else:
                    results[slot] = None
                self._owner[slot] = item.request
                self._ids[slot].append(item.token)
            self._failed = False
            return results
