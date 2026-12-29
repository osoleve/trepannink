"""Host-only checks of the validation and streaming evidence paths."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from bench import validate_release as val
from bench.audit_pairs import raw
from bench.matched import request
from bench.token_stream import Reader, digest
from trepannink.engine import Record, ROW_BYTES
from trepannink.sampling import Settings


class Diagnostics(unittest.TestCase):
    def test_reference_domains_and_untied_selection(self):
        data = dict(tokens=np.array([1], "<i4"), states=np.zeros((1, 338, 3), "<u2"),
                    scores=np.zeros((1, 5), "<f4"), ids=np.tile(np.arange(8, dtype="<i4"), (1, 48, 1)),
                    weights=np.ones((1, 48, 8), "<f4"), corrected=np.zeros((1, 48, 128), "<f4"))
        with patch.multiple(val, WIDTH=3, VOCAB=5):
            val.validate(data, [1])
            for field, value in [("states", 0x7f80), ("weights", np.inf), ("scores", np.nan),
                                 ("ids", -1), ("tokens", 2), ("corrected", -1.)]:
                arr = data[field].copy()
                arr.flat[0] = value
                with self.assertRaises(ValueError, msg=field):
                    val.validate(dict(data, **{field: arr}), [1])

    def test_probability_shift_and_gate_threshold_are_independent(self):
        a = np.asarray([[1., 1., 0.], [1., 0., 0.]])
        gates = dict(changes=0, max_score_error=1e-6, max_weight_error=2e-6)
        same = val.outcome(a, a)
        self.assertTrue(val.accepted(same, gates))
        self.assertFalse(val.accepted(same, dict(gates, changes=1)))
        self.assertFalse(val.accepted(same, dict(gates, max_weight_error=2.1e-5)))
        b = val.outcome(a, a * 10)
        self.assertEqual(b["ties"], [1, 1])
        self.assertEqual(b["disagreements"], 0)
        self.assertFalse(val.accepted(b, gates))
        c = val.outcome(a, a[:, ::-1])
        self.assertGreater(c["max_regret"], 0.)
        self.assertEqual(c["mismatches"][-1]["ids"], [0, 2])

    def test_receipt_includes_three_selected_endpoints(self):
        scores = np.array([[0., 1., 0.], [1., 0., 0.]], dtype="<f4")
        states = np.zeros((2, 338, 4), dtype="<u2")
        states[1, 210, 2] = 123
        data = dict(states=states, scores=scores)
        receipt = val.target_receipt(data, dict(cached=data), 1, [0])
        binary = states[1, [126, 210, 294]].tobytes()+scores[1].tobytes()+bytes(4)
        self.assertEqual(receipt["trace_sha256"], hashlib.sha256(binary).hexdigest())
        self.assertTrue(receipt["exact"])
        self.assertFalse(val.target_receipt(data, {}, 1, [1])["exact"])

    def test_complete_raw_capture_and_tamper(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            row = Record(31, 0, 0, digest([11]), Settings(0, 1), 77, .3, 0,
                         bytes(ROW_BYTES), 1, "none", "cuda")
            with Reader(folder, 31, [11]) as reader:
                with self.assertRaisesRegex(ValueError, "metadata"):
                    reader.add(replace(row, position=1))
                reader.add(row)
            size = ROW_BYTES + 4
            receipt = dict(request=31, bytes=size, records=1, sha256=hashlib.sha256(bytes(size)).hexdigest())
            self.assertEqual(raw(folder, receipt, [11], [0]), receipt["sha256"])
            with self.assertRaises(ValueError):
                raw(folder, receipt, [11], [1])
            with self.assertRaises(ValueError):
                raw(folder, receipt, [12], [0])
            p = folder/"0031.bin"
            p.write_bytes(bytes(size-1))
            with self.assertRaisesRegex(ValueError, "short"):
                raw(folder, receipt, [11], [0])

    def test_counters_and_output(self):
        import io
        data = ([16, 11], [220, 17], None, 1, 2, 3)
        for delta, ok in [((2, 0), True), ((2, 1), False), ((3, 0), False)]:
            evidence = io.StringIO()
            with patch("bench.matched.counters", side_effect=[(0, 0), delta]), \
                    patch("bench.matched.stream", return_value=data):
                args = (8004, "vllm", "count", data[0], data[1], 0, "salt", None, {}, evidence, 1)
                if ok:
                    self.assertIsNone(request(*args)["trace"])
                    self.assertEqual(json.loads(evidence.getvalue())["tokens"], data[1])
                else:
                    with self.assertRaisesRegex(ValueError, "cache"):
                        request(*args)
