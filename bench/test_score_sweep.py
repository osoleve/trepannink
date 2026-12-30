from io import StringIO
import json
from pathlib import Path
import unittest

from bench.score_sweep import summarize


class SweepTest(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).parent / "results" / "tensor-long.jsonl"
        self.data = list(map(json.loads, path.read_text().splitlines()))

    def report(self):
        return summarize(StringIO("\n".join(map(json.dumps, self.data))))

    def test_retain_disagreements(self):
        self.data[1]["vllm"]["token"] += 1
        report = self.report()
        self.assertEqual(sum(x["mismatches"] for x in report), 1)
        self.assertEqual(sum(x["pairs"] for x in report), 12)

    def test_require_balanced_pairs_and_stable_traces(self):
        for k, v in (("first", "wrong"), ("trace_sha256", "0"*64), ("repeat", 10)):
            saved = self.data[1][k]
            self.data[1][k] = v
            with self.assertRaises(ValueError):
                self.report()
            self.data[1][k] = saved
        self.data.pop()
        with self.assertRaises(ValueError):
            self.report()
