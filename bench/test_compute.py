import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bench.audit_long import audit
from bench.compute import measure


class ComputeTests(unittest.TestCase):
    def test_public_pairs_and_medians(self):
        folder = Path(__file__).parent / "results"
        saved = json.loads((folder / "compute-audit.json").read_text())
        self.assertEqual(saved.pop("verified_bytes"), 48*814060)
        path = folder / "compute-long.jsonl"
        self.assertEqual(audit(path), saved)
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.jsonl"
            rows = path.read_text().splitlines()
            rows[1] = json.dumps({**json.loads(rows[1]), "trace_sha256": "1"*64})
            bad.write_text("\n".join(rows))
            with self.assertRaisesRegex(ValueError, "unstable trace"):
                audit(bad)

    def test_measure_order_and_counts(self):
        kernels = []
        for n in range(48):
            kernels += [("tensor_route", 10), ("select_experts", 10), ("tile_slots", 10)]
            kernels += [("quantize4", 10), ("scaled4", 10)]*2 if n < 44 else [("tiled", 10)]*2
            kernels += [("combine", 10), ("unrelated", 20)]
        row, = measure(kernels, [1024])
        self.assertEqual(row["ns"]["scaled4"], 880)
        self.assertEqual(row["ns"]["tiled"], 80)
        self.assertEqual(row["useful_flops"], 2*2304*3456*8*1024*48)
        for broken in (kernels[1:], kernels[:-3], kernels + [("scaled4", 1)]):
            with self.assertRaises(ValueError):
                measure(broken, [1024])
