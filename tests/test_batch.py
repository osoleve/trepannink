"""The scheduler can interleave requests, release abandoned lanes and fail safely."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import struct
from threading import Barrier, Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from trepannink.batch import Continuous
from trepannink.engine import WIDTH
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
    def test_four_snapshot_reuse_and_cache_salt(self):
        class Four(LaneModel):
            def __init__(self):
                super().__init__()
                self.inputs = [[] for _ in range(4)]
                self.backup = [()] * 4
                self.forks = [()] * 4

            def reset(self, i):
                super().reset(i)
                self.backup[i] = self.forks[i] = ()

            def checkpoint(self, i, *, fork=False):
                (self.forks if fork else self.backup)[i] = self.prefix(i)

            def saved(self, i, *, fork=False):
                return (self.forks if fork else self.backup)[i]

            def restore(self, i, req, *, fork=False):
                self.inputs[i] = list(self.saved(i, fork=fork))
                if len(self.backup[i]) > len(self.inputs[i]):
                    self.backup[i] = ()

        lanes = Four()
        with (Continuous(SimpleNamespace(capacity=128), lanes=lanes, width=4, snapshots=True) as s,
              ThreadPoolExecutor(4) as pool):
            work = [pool.submit(list, request(s, i, [21+i], 8)) for i in range(4)]
            self.assertTrue(lanes.busy.wait(3))
            with s.cv:
                self.assertTrue(s.cv.wait_for(lambda: len(s.waiting)+len(s.slots) == 4, timeout=3))
            lanes.resume.set()
            for i, job in enumerate(work):
                self.assertEqual(job.result(5)[0].token, 21+i)
            self.assertIn(4, lanes.sizes)
            list(request(s, 10, [13, 12], 8))
            # Same prompt prefix, followed by a different reply.
            again = list(request(s, 11, [13, 12, 42, 43], 2))
            self.assertEqual(again[0].token, 110)
            self.assertEqual(s.cached_tokens, 1)
            list(s.generate([13, 12, 42, 43], steps=1, settings=Settings(0, 1), seed=33,
                            request=12, sampler=None, incremental=True, pipeline=True,
                            cancelled=lambda: False, image_embeddings=None, cache_salt="other"))
            self.assertEqual(s.cached_tokens, 0)
            # A sibling user question after a tool turn can recover the
            # earlier parent without borrowing a divergent suffix.
            parent = [200000, 13, 11, 10, 7]
            list(request(s, 20, parent, 2))
            list(request(s, 21, parent+[8, 200000, 22, 23], 2))
            self.assertEqual(s.cached_tokens, len(parent)-1)
            list(request(s, 22, parent+[8, 200000, 22, 23, 14, 18], 2))
            for req in (23, 24):
                sibling = parent+[8, 200000, req, 1]
                out = list(request(s, req, sibling, 2))
                self.assertEqual(s.cached_tokens, len(parent)-1)
                self.assertEqual(out[0].token, sum(sibling) % 1000)

        # An exact retry restores the snapshot without writing it again.
        # A longer prompt still needs a new one.
        lanes = Four()
        lanes.resume.set()
        with Continuous(SimpleNamespace(capacity=128), lanes=lanes, width=4, snapshots=True) as s:
            with patch.object(lanes, "checkpoint", wraps=lanes.checkpoint) as save:
                first = list(request(s, 30, parent, 2))
                self.assertEqual(save.call_count, 1)
                again = list(request(s, 31, parent, 2))
                self.assertEqual(s.cached_tokens, len(parent)-1)
                self.assertEqual([r.token for r in again], [r.token for r in first])
                self.assertEqual(save.call_count, 1)
                list(request(s, 32, parent+[8], 2))
                self.assertEqual(save.call_count, 2)
                self.assertEqual(lanes.saved(0), tuple(parent))

        lanes = Four()
        lanes.resume.set()
        with Continuous(SimpleNamespace(capacity=128), lanes=lanes, width=4,
                        snapshots=True, fork_cache=False) as s:
            list(request(s, 20, parent, 2))
            list(request(s, 21, parent+[8, 200000, 22, 23], 2))
            self.assertEqual(s.cached_tokens, len(parent)-1)
            list(request(s, 22, parent+[8, 200000, 99, 1], 2))
            self.assertEqual(s.cached_tokens, 0)
            self.assertFalse(any(lanes.forks))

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

    def test_reader_backpressure_is_distinct_from_an_empty_lane(self):
        lanes = LaneModel()
        lanes.resume.set()
        rounds = []
        with Continuous(SimpleNamespace(capacity=128), lanes=lanes,
                        on_round=lambda *event: rounds.append(event)) as s:
            slow = request(s, 1, [7], 5)
            next(slow)
            with s.cv:
                self.assertTrue(s.cv.wait_for(lambda: len(s.slots[0].out) == 2, timeout=3))
            self.assertEqual(len(list(request(s, 2, [8, 9], 2))), 2)
            self.assertEqual(len(list(slow)), 4)
        self.assertEqual([event for event in rounds if event[0]], [
            ((0,), (1,), ()), ((0,), (), ((1, 2),)), ((0,), (), ((1, 2),))])
        self.assertEqual(len(rounds), 8)

    def test_bad_sample_only_retires_its_job(self):
        class Four(LaneModel):
            def __init__(self):
                super().__init__()
                self.inputs = [[] for _ in range(4)]

            def step(self, inputs):
                result = super().step(inputs)
                return {i: (tok, bytes(3*WIDTH*2+4)) for i, (tok, _) in result.items()}

        lanes = Four()
        error = ValueError("bad sample")
        with (Continuous(SimpleNamespace(capacity=128), lanes=lanes, width=4) as s,
              ThreadPoolExecutor(4) as pool):
            # Hold the first step until all three peers are queued. Fail on
            # the second decision, while all four lanes are in the batch.
            rows = s.generate([7], steps=4, settings=Settings(1, 1), seed=33, request=0,
                              sampler=Mock(side_effect=[(8, 1), error]),
                              incremental=True, pipeline=False, cancelled=lambda: False,
                              image_embeddings=None)
            first = pool.submit(next, rows)
            self.assertTrue(lanes.busy.wait(3))
            peers = [pool.submit(list, request(s, i, [i])) for i in (1, 2, 3)]
            with s.cv:
                self.assertTrue(s.cv.wait_for(lambda: len(s.waiting) == 3, timeout=3))
            lanes.resume.set()
            self.assertEqual(first.result(5).token, 8)
            with self.assertRaisesRegex(ValueError, "bad sample") as caught:
                next(rows)
            self.assertIs(caught.exception, error)
            self.assertEqual(lanes.sizes[:2], [1, 4])
            for i, job in enumerate(peers, 1):
                self.assertEqual([r.token for r in job.result(5)], [i, 2*i, 4*i, 8*i])
            self.assertEqual([r.token for r in request(s, 5, [16], 2)], [16, 32])
            self.assertEqual(lanes.prefix(0), (16, 16))
            self.assertIsNone(s.error)

    def test_failure_propagates(self):
        lanes = LaneModel()
        lanes.resume.set()
        lanes.fail = True
        with Continuous(SimpleNamespace(capacity=128), lanes=lanes) as s:
            for i in (0, 1):
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    list(request(s, i, [44]))
