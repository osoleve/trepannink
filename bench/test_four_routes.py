import json
from pathlib import Path
import unittest

import numpy as np

from bench.four_routes import CASES, STEPS, counts


RESULTS = Path(__file__).with_name("results")


class RouteCounts(unittest.TestCase):
    def test_route_probe(self):
        run = json.loads((RESULTS/"four-fork-routes.json").read_bytes())
        profile = json.loads((RESULTS/"four-fork-profile.json").read_bytes())
        timing = json.loads((RESULTS/"four-fork-timing.json").read_bytes())
        self.assertEqual(run["fixture"], timing["fixture"])
        self.assertEqual(run["cases"], profile["cases"])
        self.assertEqual(run["steps"], STEPS)
        self.assertEqual(run["results"]["recorded"]["payload_sha256"], profile["payload_sha256"])
        for label in ("recorded", "random_ids"):
            result = run["results"][label]
            hist = result["histogram"]
            self.assertEqual((len(hist), sum(hist[:8]), sum(hist)), (33, 0, 48*STEPS))
            self.assertAlmostEqual(sum(i*n for i, n in enumerate(hist))/sum(hist),
                                   result["experts_per_visit"])
            self.assertEqual(len(result["step_ms"]), 2)
            self.assertGreater(min(result["step_ms"]), 0)

    def test_profile_coverage(self):
        profile = json.loads((RESULTS/"four-fork-profile.json").read_bytes())
        self.assertEqual(tuple(map(tuple, profile["cases"])), CASES)
        self.assertEqual(sum(profile[k] for k in ("warmup", "timed", "profiled")), STEPS)
        visits = 48*profile["profiled"]
        for label, score, factor in (("previous", "scores", 4), ("candidate", "lane_scores", 1)):
            kernels = profile[label]["kernels"]
            self.assertEqual(kernels["grouped"]["launches"], 2*visits)
            for k in (score, "prepare", "probabilities", "vector_mix", "apply_gate"):
                self.assertEqual(kernels[k]["launches"], factor*visits)
            self.assertLess(sum(row["ns"] for row in kernels.values()), profile[label]["kernel_ns"])

    def test_all_shared_and_all_disjoint(self):
        shared = np.broadcast_to(np.arange(8), (2, 4, 48, 8))
        info = counts(shared)
        self.assertEqual(info["histogram"][8], 96)
        self.assertEqual(info["experts_per_visit"], 8)
        self.assertEqual(info["weight_bytes_per_step"],
                         8 * 2304 * (2304+1152) * (44*9/16+4*33/32))
        separate = shared + 8*np.arange(4)[None, :, None, None]
        self.assertEqual(counts(separate)["weight_bytes_per_step"], 4*info["weight_bytes_per_step"])

    def test_bad_experts(self):
        shared = np.broadcast_to(np.arange(8), (2, 4, 48, 8))
        for routes in (shared[:0], shared[:, :3], shared[..., ::-1], shared*0, shared+122):
            with self.assertRaises(ValueError):
                counts(routes)
