"""Four-slot sampler integration. Use the same release checkpoint as test_lanes."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from hashlib import sha256
import os
import random
from threading import Event, Lock
from types import SimpleNamespace
import unittest

import numpy as np

from trepannink.batch import Continuous, _Job
from trepannink.chat import STOP_IDS
from trepannink.engine import WIDTH
from trepannink.gpu_sampling import GpuSampler
from trepannink.lanes import Lanes
from trepannink.native import Decoder
from trepannink.sampling import Settings


class SchedulerFeedback(unittest.TestCase):
    def test_stop_before_launch_and_disconnect_after_launch(self):
        # Hold the first prompt until the other clients arrive. A known
        # stop prevents launch. A later disconnect must undo it.
        for mode in ("stop", "mapped", "ignore", "disconnect"):
            output_map = (SimpleNamespace(token=lambda t: STOP_IDS[1] if t == 71 else t)
                          if mode == "mapped" else None)
            first = dict(stop=STOP_IDS[0], mapped=71, ignore=STOP_IDS[1], disconnect=42)[mode]
            entered, resume, pending, verify = (Event() for _ in range(4))
            sampler = object.__new__(GpuSampler)
            sampler._lock = Lock()
            sampler._handle = sampler._lanes = C.c_void_p(1)
            sampler._small = False
            sampler.hits = 0

            class Four:
                device_sampling = feedback = True
                ahead = False
                launched = 0
                cancelled = 0

                def prefix(self, slot):
                    assert not self.ahead
                    return ()

                def reset(self, slot):
                    assert not self.ahead

                def prefill(self, slot, ids, request):
                    entered.set()
                    assert resume.wait(5)

                def step(self, inputs, *, sampling, advance):
                    self.ahead = False  # consume a matching pending forward
                    for k, i in enumerate(sorted(inputs)):
                        sampling.choices[k].token = first if i == 0 and inputs[i][2] == 0 else 42
                        sampling.choices[k].retained = 1
                    if advance and advance():
                        self.ahead = True
                        self.launched += 1
                        pending.set()
                        if mode == "disconnect":
                            assert verify.wait(5)
                    return {i: (9, b"") for i in inputs}

                def cancel_ahead(self):
                    assert self.ahead
                    self.ahead = False
                    self.cancelled += 1

            lanes = Four()
            d = SimpleNamespace(capacity=32, output_map=output_map)
            with (self.subTest(mode=mode), Continuous(d, lanes=lanes, width=4) as engine,
                  ThreadPoolExecutor(4) as pool):
                cancel = Event()

                def read(i):
                    return list(engine.generate([5, 6] if not i else [6], steps=2, settings=Settings(), seed=19,
                                                request=i, ignore_eos=mode == "ignore" and i == 0,
                                                sampler=sampler, cancelled=cancel.is_set if not i else lambda: False,
                                                incremental=True, pipeline=False, image_embeddings=None))

                client = pool.submit(read, 0)
                self.assertTrue(entered.wait(5))
                peers = [pool.submit(read, i) for i in (1, 2, 3)]
                with engine.cv:
                    self.assertTrue(engine.cv.wait_for(lambda: len(engine.waiting)==3, timeout=5))
                resume.set()
                if mode == "disconnect":
                    self.assertTrue(pending.wait(5))
                    cancel.set()
                    with engine.cv:
                        engine.cv.notify_all()
                    with self.assertRaises(ConnectionAbortedError):
                        client.result(5)
                    verify.set()
                else:
                    expected = [STOP_IDS[0] if mode == "stop" else STOP_IDS[1]]
                    if mode == "ignore":
                        expected.append(42)
                    self.assertEqual([r.token for r in client.result(5)], expected)
                for peer in peers:
                    self.assertEqual([r.token for r in peer.result(5)], [42]*2)
                self.assertEqual(lanes.launched, int(mode in ("ignore", "disconnect")))
                self.assertEqual(lanes.cancelled, int(mode == "disconnect"))
                self.assertFalse(lanes.ahead)


def decoder(reduced=False):
    return Decoder(os.environ["TREPANNINK_FOUR_MODEL"], 2048, head_dtype="float32",
                   block_prefill=True, release_file_cache=True, prefill_window=2048,
                   mma_attention=True, nvfp4_prefill=True, row_major_experts=True,
                   compact_decode=True, partial_tiles=True, ink_8859_1=reduced)


@unittest.skipUnless(os.getenv("TREPANNINK_FOUR_MODEL"), "opt-in batched CUDA sampling")
class FourSampling(unittest.TestCase):
    def test_masks_uniforms_and_feedback(self):
        for reduced in (False, True):
            with (self.subTest(reduced=reduced), decoder(reduced) as d,
                  GpuSampler(small_nucleus=True) as small, GpuSampler() as full):
                lanes = Lanes(d, 4)
                self.assertTrue(lanes.device_sampling)
                config = [Settings(.65, .95), Settings(0., 1.), Settings(2., 1.), Settings(.01, .5)]
                jobs = {i: _Job([31+i], 24, config[i], 101+i, i, small, output_map=d.output_map)
                        for i in range(4)}
                rng = [random.Random(jobs[i].seed) for i in range(4)]
                with Continuous(d, lanes=lanes, width=4) as engine:
                    for k, mask in enumerate([15, *range(1, 16), 15]):
                        for job in jobs.values():
                            job.sampler = full if k == 0 else small
                        inputs = {i: (jobs[i].token, i, jobs[i].step, True)
                                  for i in reversed(range(4)) if (1 << i) & mask}
                        results, draws = engine._decode(inputs, jobs)
                        self.assertEqual(draws.keys(), inputs.keys())
                        for i in inputs:
                            job = jobs[i]
                            u = rng[i].random()
                            scores = np.frombuffer(results[i][1], "<f4", offset=3*WIDTH*2)
                            index, count = full(scores, u, config[i])
                            self.assertEqual(draws[i], (u, index, count))
                            record = job.accept(results[i], draws[i])
                            self.assertEqual(record.token, d.output_map.token(index) if reduced else index)
                            self.assertEqual(record.uniform, u)
                            self.assertEqual(record.retained, count)
                            self.assertEqual(lanes.prefix(i)[-1], inputs[i][0])
                self.assertGreater(small.hits, 0)
                self.check_feedback(lanes, d.output_map, small)
                self.check_chat_stop(d, lanes, small)

    def check_chat_stop(self, d, lanes, sampler):
        # Pinned "Say hi." / "Hi!" exchange, ending just before the
        # assistant stop. Only the last physical slot honors EOS.
        ids = [200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010,
               200000, 200004, 35240, 151003, 13, 200010, 200001, 200004, 4896, 0, 200010]
        jobs = {}
        for i in range(4):
            lanes.reset(i)
            lanes.prefill(i, ids[:-1], i)
            jobs[i] = _Job(ids, 3, Settings(0., 1.), 101+i, i, sampler,
                           ignore_eos=i != 3, output_map=d.output_map)
        inputs = {i: (ids[-1], i, 0, True) for i in reversed(range(4))}
        before = lanes.feedback_counts()
        with Continuous(d, lanes=lanes, width=4) as engine:
            results, draws = engine._decode(inputs, jobs)
            row = jobs[3].accept(results[3], draws[3])
            self.assertEqual(row.token, STOP_IDS[0])
            self.assertFalse(engine._ahead)
        self.assertEqual(lanes.feedback_counts(), before)

    def check_feedback(self, lanes, output_map, sampler):
        # Both a first wrap and a later wrap. Other slots are still short.
        lengths = (1023, 1028, 17, 1)
        for i, n in enumerate(lengths):
            lanes.reset(i)
            lanes.prefill(i, [(457*k+i) % 31001 for k in range(n)], 100+i)
            lanes.checkpoint(i)

        def digest(results):
            return {i: (token, sha256(payload).digest()) for i, (token, payload) in results.items()}

        def trial(base, action, ahead):
            for i in range(4):
                lanes.restore(i, base+i)
            inputs = {i: (61+i, base+i, 0, True) for i in range(4)}
            with sampler._batch([(Settings(20., 1.), .71)] + [(Settings(.65, .95), .44)]*3) as batch:
                first = lanes.step(inputs, sampling=batch, advance=(lambda: True) if ahead else None)
            for i in range(4):
                self.assertEqual(len(lanes.prefix(i)), lengths[i]+1)
            tokens = [choice.token for choice in batch.choices]
            if output_map:
                mapped = [output_map.token(t) for t in tokens]
                self.assertNotEqual(mapped, tokens)
                tokens = mapped
            if action == "cancel":
                lanes.cancel_ahead()
                for i in range(4):
                    lanes.rebind(i, lanes.prefix(i), base+4+i)
                base += 4
            elif action == "prefill":
                lanes.prefill(1, [31, 32, 33], base+1)
            elif action == "replace":
                tokens[2] = (tokens[2]+1) % 31001
            elif action == "snapshot":
                lanes.checkpoint(0, fork=True)
                lanes.prefill(0, [91, 92], base)
                lanes.restore(0, base+4, fork=True)
            next_inputs = {i: (tokens[i], base+i+(4 if action=="snapshot" and i==0 else 0), 1, True)
                           for i in range(4) if action != "mask" or i != 1}
            following = lanes.step(next_inputs)
            if action == "mask":
                following.update(lanes.step({1: (103, base+1, 1, True)}))
            return digest(first), digest(following)

        for j, action in enumerate(("commit", "cancel", "mask", "replace", "prefill", "snapshot")):
            with self.subTest(action=action):
                expected = trial(200+j*20, action, False)
                before = lanes.feedback_counts()
                actual = trial(210+j*20, action, True)
                self.assertEqual(actual, expected)
                delta = {k: v-before[k] for k, v in lanes.feedback_counts().items()}
                self.assertEqual(delta, dict(launched=1, committed=int(action=="commit"),
                                             cancelled=int(action!="commit")))
