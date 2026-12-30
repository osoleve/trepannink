"""Public timing receipts and an artificial full-to-reduced record."""
import json
from pathlib import Path
import struct
from unittest import TestCase

import numpy as np

from bench.ink_pairs import report
from bench.ink_projection import projected
from trepannink.engine import WIDTH, VOCAB


class InkTest(TestCase):
    def test_projection_preserves_bits_and_feedback_id(self):
        states = b"\x55"*(6*WIDTH)
        scores = np.arange(VOCAB, dtype="<f4")
        scores[11] = -0.
        chosen = struct.pack("<I", VOCAB-1)
        ids = np.array([11, 707, VOCAB-1], dtype="<u4")
        full = states + scores.tobytes() + chosen
        self.assertEqual(projected(full, ids),
                         states + struct.pack("<fff", -0., 707., VOCAB-1) + chosen)
        with self.assertRaises(ValueError):
            projected(full[:-1], ids)

    def test_measured_pairs(self):
        data = json.loads((Path(__file__).parent/"results"/"ink-8859-1.json").read_bytes())
        for key, result in report(data).items():
            pairs = data[key]["pairs"]
            self.assertEqual(result["wins"], sum(p["T"]["seconds"] < p["V"]["seconds"] for p in pairs))
            self.assertAlmostEqual(result["mean_saved_pct"], sum(result["by_order_pct"].values())/2)
            self.assertAlmostEqual(result["mean_saved_pct"], sum(result["leave_one_out_pct"])/6)
        data["ink"]["pairs"][-1]["T"]["resampled"] -= 1
        with self.assertRaisesRegex(ValueError, "incomplete audit"):
            report(data)
