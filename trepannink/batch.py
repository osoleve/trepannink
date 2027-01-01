"""Continuously admit text requests to independent native KV lanes."""
from collections import deque
from dataclasses import dataclass, field
import hashlib
import random
import struct
from threading import Condition, Thread, local

import numpy as np

from .chat import STOP_IDS, _USER
from .engine import Record, VOCAB, WIDTH
from .gpu_sampling import GpuSampler
from .native import select


@dataclass
class _Job:
    ids: list
    steps: int
    settings: object
    seed: int
    request: int
    sampler: object
    ignore_eos: bool = False
    salt: str = ""
    output_map: object = None
    cached: int = 0
    consumed: int = 0
    step: int = 0
    finished: bool = False
    out: deque = field(default_factory=deque)
    error: Exception | None = None

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        self.prefix = hashlib.sha256(struct.pack(f"<{len(self.ids)}I", *self.ids))
        self.token = self.ids[-1]

    def accept(self, result, draw=None):
        token, payload = result
        if draw is None:
            u, retained = self.rng.random(), 1
        else:
            u, token, retained = draw
        if draw is None and self.settings.temperature:
            scores = np.frombuffer(payload, "<f4", offset=3*WIDTH*2)
            sample = self.sampler or select
            if type(sample) is GpuSampler:
                sample = sample._sample_verified
            token, retained = sample(scores, u, self.settings)
        if self.output_map and (draw is not None or self.settings.temperature):
            token = self.output_map.token(token)
        record = Record(self.request, self.step, len(self.ids)+self.step-1,
                        self.prefix.hexdigest(), self.settings, self.seed, u,
                        token, payload, retained, "none", "cuda", self.output_map)
        self.step += 1
        self.token = token
        self.prefix.update(struct.pack("<I", token))
        return record


class Continuous:
    """One GPU thread. HTTP consumers drain at most two waiting rows each."""
    continuous = True

    def __init__(self, decoder, *, lanes=None, width=2, snapshots=False, fork_cache=True,
                 on_round=None):
        self.capacity = decoder.capacity
        self.output_map = getattr(decoder, 'output_map', None)
        if lanes is None:
            from .lanes import Lanes
            lanes = Lanes(decoder, width)
        self.lanes = lanes
        self.width = width
        self.snapshots = snapshots
        self.fork_cache = snapshots and fork_cache
        self.salts = [None] * width
        self.chunk = getattr(decoder, "prefill_window", None) or 32
        self.on_round = on_round
        self._local = local()
        self.cv = Condition()
        self.waiting = deque()
        self.slots = {}
        self.closing = False
        self.error = None
        self._ahead = False
        self.worker = Thread(target=self._run, name="trepannink-decode")
        self.worker.start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        with self.cv:
            self.closing = True
            self.cv.notify_all()
        self.worker.join()

    @property
    def cached_tokens(self):
        return self._local.cached

    def generate(self, ids, *, steps, settings, seed, request, sampler, incremental,
                 pipeline, cancelled, image_embeddings, ignore_eos=False, cache_salt=""):
        if (image_embeddings is not None or not ids or len(ids)+steps > self.capacity
                or steps < 1 or any(type(x) is not int or not 0 <= x < VOCAB for x in ids)):
            raise ValueError("bad text request")
        job = _Job(list(ids), steps, settings, seed, request, sampler, ignore_eos, cache_salt,
                   output_map=self.output_map)
        with self.cv:
            if self.closing or self.error:
                raise RuntimeError("worker unavailable")
            if any(x.request == request for x in (*self.slots.values(), *self.waiting)):
                raise ValueError("duplicate active request")
            self.waiting.append(job)
            self.cv.notify_all()
        try:
            while True:
                if cancelled():
                    raise ConnectionAbortedError()
                with self.cv:
                    if self.error or self.closing:
                        raise RuntimeError("worker unavailable") from self.error
                    if not job.out:
                        if job.error is not None:
                            raise job.error
                        if job.finished:
                            return
                        self.cv.wait(.1)
                        continue
                    row = job.out.popleft()
                    self._local.cached = job.cached
                    self.cv.notify_all()
                yield row
        finally:
            with self.cv:
                job.finished = True
                job.out.clear()
                self.cv.notify_all()

    def _admit(self):
        # Called only by the GPU owner. Prefer a matching full history.
        for i in list(self.slots):
            if self.slots[i].finished:
                del self.slots[i]
        while self.waiting and len(self.slots) < self.width:
            j = self.waiting.popleft()
            if j.finished:
                continue
            free = [i for i in range(self.width) if i not in self.slots]
            saved = {i: self.lanes.prefix(i) for i in free}
            hits = []
            for i in free:
                if self.salts[i] != j.salt:
                    continue
                options = [saved[i]]
                if self.snapshots:
                    options.append(self.lanes.saved(i))
                if self.fork_cache:
                    options.append(self.lanes.saved(i, fork=True))
                for restore, p in enumerate(options):
                    if p and len(p) < len(j.ids) and tuple(j.ids[:len(p)]) == p:
                        hits.append((len(p), -restore, i))
            if hits:
                length, neg_bank, i = max(hits)
                if neg_bank:
                    self.lanes.restore(i, j.request, fork=neg_bank == -2)
                else:
                    self.lanes.rebind(i, saved[i], j.request)
                j.consumed = j.cached = length
                # The next user message can start a sibling conversation.
                # Keep the verified common prefix through subsequent turns
                # without splitting a prefill block or inspecting prose.
                if (self.fork_cache and neg_bank != -2 and _USER in j.ids[length:]
                        and _USER in j.ids[:length]):
                    self.lanes.checkpoint(i, fork=True)
            else:
                i = min(free, key=lambda lane: len(saved[lane]))
                self.lanes.reset(i)
            self.salts[i] = j.salt
            self.slots[i] = j

    def _decode(self, inputs, ready):
        # Compact in native slot order even when the scheduler reused a gap.
        sampler = ready[next(iter(inputs))].sampler
        if (type(sampler) is GpuSampler and sampler._lanes and sampler._handle
                and getattr(self.lanes, "device_sampling", False) is True
                and all(ready[i].sampler is sampler for i in inputs)):
            slots = sorted(inputs)
            draws = [(ready[i].settings, ready[i].rng.random()) for i in slots]
            self._ahead = False

            def advance():
                # Sampling has completed. Any known stop changes the next
                # batch, so skip the whole speculative forward.
                for k, i in enumerate(slots):
                    if ready[i].ignore_eos:
                        continue
                    token = batch.choices[k].token
                    if self.output_map is not None:
                        token = self.output_map.token(token)
                    if token in STOP_IDS:
                        return False
                # Readers can drain a previous reply during the forward.
                # Check their queues after sampling, before trace validation.
                with self.cv:
                    self._ahead = not self.closing and all(
                        not ready[i].out and not ready[i].finished
                        and ready[i].step+1 < ready[i].steps for i in slots)
                    return self._ahead

            # A vacant slot could admit a different batch on the next tick.
            stable = len(slots) == 4 and getattr(self.lanes, "feedback", False) is True
            with sampler._batch(draws) as batch:
                results = self.lanes.step(inputs, sampling=batch, advance=advance if stable else None)
            return results, {i: (draws[k][1], batch.choices[k].token, batch.choices[k].retained)
                             for k, i in enumerate(slots)}
        self._ahead = False
        return self.lanes.step(inputs), {}

    def _next_round(self):
        while True:
            with self.cv:
                if self._ahead and (self.closing or any(j.finished for j in self.slots.values())):
                    self._ahead = False
                elif self.closing:
                    return None, ()
                else:
                    self._admit()
                    ready = {i: j for i, j in self.slots.items() if len(j.out) < 2}
                    if not ready:
                        self.cv.wait()
                        continue
                    # A reader can drain its queue while another lane prefills.
                    held = tuple(i for i in self.slots if i not in ready) if self.on_round else ()
                    return ready, held
            # Drain before admission, without blocking unrelated readers.
            self.lanes.cancel_ahead()

    def _run(self):
        try:
            while True:
                ready, held = self._next_round()
                if ready is None:
                    return
                # Interleave a single prompt block per lane and round. Never
                # wait for an occupied lane's client to consume its next row.
                inputs = {}
                for i, j in ready.items():
                    remaining = len(j.ids)-1-j.consumed
                    if remaining:
                        chunk = j.ids[j.consumed:j.consumed+min(self.chunk, remaining)]
                        self.lanes.prefill(i, chunk, j.request)
                        j.consumed += len(chunk)
                    else:
                        # Restoring this exact prompt leaves its snapshot intact.
                        if (self.snapshots and not j.step and j.consumed
                                and self.lanes.prefix(i) != self.lanes.saved(i)):
                            self.lanes.checkpoint(i)
                        inputs[i] = (j.token, j.request, j.step, True)
                if self.on_round is not None:
                    self.on_round(held, tuple(i for i in ready if i not in inputs),
                                  tuple((i, ready[i].request) for i in inputs))
                if inputs:
                    results, draws = self._decode(inputs, ready)
                    for i in inputs:
                        j = ready[i]
                        # Publish only after the entire batch was verified.
                        # A custom sampler can still fail for just one job.
                        result = results[i]
                        try:
                            row = j.accept(result, draws.get(i))
                        except Exception as exc:
                            with self.cv:
                                j.error = exc.with_traceback(None)
                                j.finished = True
                                self.cv.notify_all()
                            continue
                        with self.cv:
                            if not j.finished:
                                j.out.append(row)
                                j.finished = j.step == j.steps or (not j.ignore_eos and row.token in STOP_IDS)
                            self.cv.notify_all()
        except Exception as exc:
            with self.cv:
                self.error = exc
                self.cv.notify_all()
