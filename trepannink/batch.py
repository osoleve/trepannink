"""Continuously admit text requests to two independent native KV lanes."""
from collections import deque
from dataclasses import dataclass, field
import hashlib
import random
import struct
from threading import Condition, Thread, local

import numpy as np

from .chat import STOP_IDS
from .engine import Record, VOCAB, WIDTH
from .native import select


@dataclass
class _Job:
    ids: list
    steps: int
    settings: object
    seed: int
    request: int
    sampler: object
    cached: int = 0
    consumed: int = 0
    step: int = 0
    finished: bool = False
    out: deque = field(default_factory=deque)

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        self.prefix = hashlib.sha256(struct.pack(f"<{len(self.ids)}I", *self.ids))
        self.token = self.ids[-1]

    def accept(self, result):
        token, payload = result
        u, retained = self.rng.random(), 1
        if self.settings.temperature:
            scores = np.frombuffer(payload, "<f4", offset=3*WIDTH*2)
            token, retained = (self.sampler or select)(scores, u, self.settings)
        record = Record(self.request, self.step, len(self.ids)+self.step-1,
                        self.prefix.hexdigest(), self.settings, self.seed, u,
                        token, payload, retained, "none", "cuda")
        self.step += 1
        self.token = token
        self.prefix.update(struct.pack("<I", token))
        return record


class Continuous:
    """One GPU thread. HTTP consumers drain at most two waiting rows each."""
    continuous = True

    def __init__(self, decoder, *, lanes=None):
        self.capacity = decoder.capacity
        if lanes is None:
            from .lanes import Lanes
            lanes = Lanes(decoder)
        self.lanes = lanes
        self._local = local()
        self.cv = Condition()
        self.waiting = deque()
        self.slots = {}
        self.closing = False
        self.error = None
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
                 pipeline, cancelled, image_embeddings):
        if (image_embeddings is not None or not ids or len(ids)+steps > self.capacity
                or steps < 1 or any(type(x) is not int or not 0 <= x < VOCAB for x in ids)):
            raise ValueError("bad text request")
        job = _Job(list(ids), steps, settings, seed, request, sampler)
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
        while self.waiting and len(self.slots) < 2:
            j = self.waiting.popleft()
            if j.finished:
                continue
            free = [i for i in (0, 1) if i not in self.slots]
            saved = {i: self.lanes.prefix(i) for i in free}
            hits = [i for i, p in saved.items() if p and len(p) < len(j.ids)
                    and tuple(j.ids[:len(p)]) == p]
            if hits:
                i = max(hits, key=lambda lane: len(saved[lane]))
                self.lanes.rebind(i, saved[i], j.request)
                j.consumed = j.cached = len(saved[i])
            else:
                i = min(free, key=lambda lane: len(saved[lane]))
                self.lanes.reset(i)
            self.slots[i] = j

    def _run(self):
        try:
            while True:
                with self.cv:
                    if self.closing:
                        return
                    self._admit()
                    ready = {i: j for i, j in self.slots.items() if len(j.out) < 2}
                    if not ready:
                        self.cv.wait()
                        continue
                # Interleave a single prompt block per lane and round. Never
                # wait for an occupied lane's client to consume its next row.
                inputs = {}
                for i, j in ready.items():
                    remaining = len(j.ids)-1-j.consumed
                    if remaining:
                        chunk = j.ids[j.consumed:j.consumed+min(32, remaining)]
                        self.lanes.prefill(i, chunk, j.request)
                        j.consumed += len(chunk)
                    else:
                        inputs[i] = (j.token, j.request, j.step, True)
                if inputs:
                    results = self.lanes.step(inputs)
                    for i, value in inputs.items():
                        j = ready[i]
                        row = j.accept(results[i])
                        with self.cv:
                            if not j.finished:
                                j.out.append(row)
                                j.finished = j.step == j.steps or row.token in STOP_IDS
                            self.cv.notify_all()
        except Exception as exc:
            with self.cv:
                self.error = exc
                self.cv.notify_all()
