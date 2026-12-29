"""The scheduler can interleave requests, release abandoned lanes and fail safely."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import struct
from threading import Barrier, Event
from types import SimpleNamespace
import unittest

from trepannink.batch import Continuous
from trepannink.sampling import Settings


class LaneModel:
    def __init__(self):
        self.inputs = [[], []]
        self.busy = Event()
        self.resume = Event()
        self.sizes = []
        self.fail = False

    def prefix(self, i):
        return tuple(self.inputs[i])

    def reset(self, i):
        self.inputs[i].clear()

    def rebind(self, i, ids, request):
        assert self.prefix(i) == tuple(ids)

    def prefill(self, i, ids, request):
        assert 0 < len(ids) <= 32
        self.inputs[i].extend(ids)

    def step(self, inputs):
        self.busy.set()
        if not self.resume.wait(3) or self.fail:
            raise RuntimeError("GPU unavailable")
        self.sizes.append(len(inputs))
        out = {}
        for i, (token, request, step, predict) in inputs.items():
            self.inputs[i].append(token)
            out[i] = (sum(self.inputs[i]) % 1000, b"")
        return out


def request(s, req, ids, n=4):
    return s.generate(ids, steps=n, settings=Settings(0, 1), seed=33, request=req,
                      sampler=None, incremental=True, pipeline=True, cancelled=lambda: False,
                      image_embeddings=None)


class SchedulerTest(unittest.TestCase):
    def test_independent_clients_and_slot_replacement(self):
        lanes = LaneModel()
        barrier = Barrier(4)

        def collect(k):
            barrier.wait(timeout=3)
            ids = [k]*75
            result = list(request(s, k, ids, n=12))
            for i, r in enumerate(result):
                self.assertEqual((r.request, r.position, r.step), (k, 74+i, i))
                digest = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids))
                self.assertEqual(r.prefix_sha256, digest.hexdigest())
                self.assertEqual(r.token, sum(ids) % 1000)
                ids.append(r.token)
            return len(result)

        with Continuous(SimpleNamespace(capacity=128), lanes=lanes) as s, ThreadPoolExecutor(4) as ex:
            handles = [ex.submit(collect, k) for k in range(4)]
            self.assertTrue(lanes.busy.wait(3))
            with s.cv:
                self.assertTrue(s.cv.wait_for(lambda: len(s.waiting)+len(s.slots) == 4, timeout=3))
            lanes.resume.set()
            self.assertEqual([h.result(5) for h in handles], [12]*4)
            self.assertIn(2, lanes.sizes)

    def test_rebind_and_disconnect(self):
        lanes = LaneModel()
        lanes.resume.set()
        with Continuous(SimpleNamespace(capacity=128), lanes=lanes) as s:
            ids = [12, 9]
            answer = list(request(s, 3, ids))
            self.assertEqual(s.cached_tokens, 0)
            follow = ids+[r.token for r in answer]+[8, 9]
            gen = request(s, 4, follow)
            self.assertEqual(next(gen).token, sum(follow) % 1000)
            self.assertEqual(s.cached_tokens, len(ids)+len(answer)-1)
            gen.close()
            self.assertEqual(len(list(request(s, 5, [60]))), 4)

    def test_failure_propagates(self):
        lanes = LaneModel()
        lanes.resume.set()
        lanes.fail = True
        with Continuous(SimpleNamespace(capacity=128), lanes=lanes) as s:
            for i in (0, 1):
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    list(request(s, i, [44]))
