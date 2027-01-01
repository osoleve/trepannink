"""Four-slot sampler integration. Use the same release checkpoint as test_lanes."""
import os
import random
import unittest

import numpy as np

from trepannink.batch import Continuous, _Job
from trepannink.engine import WIDTH
from trepannink.gpu_sampling import GpuSampler
from trepannink.lanes import Lanes
from trepannink.native import Decoder
from trepannink.sampling import Settings


def decoder(reduced=False):
    return Decoder(os.environ["TREPANNINK_FOUR_MODEL"], 2048, head_dtype="float32",
                   block_prefill=True, release_file_cache=True, prefill_window=2048,
                   mma_attention=True, nvfp4_prefill=True, row_major_experts=True,
                   compact_decode=True, partial_tiles=True, ink_8859_1=reduced)


@unittest.skipUnless(os.getenv("TREPANNINK_FOUR_MODEL"), "opt-in batched CUDA sampling")
class FourSampling(unittest.TestCase):
    def test_mixed_settings_masks_and_uniforms(self):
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
