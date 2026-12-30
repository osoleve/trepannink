import io
import json
from pathlib import Path
import unittest

from bench.prefill_factors import analyze


def inputs():
    source = Path(__file__).parent / 'results' / 'tensor-pp.jsonl'
    data = list(map(json.loads, source.read_text().splitlines()))
    result = []
    for window, mma in [(None, False), (2048, False), (None, True), (2048, True)]:
        data[0].update(window=window, mma_attention=mma)
        result.append([dict(row) for row in data])
    return result


def evaluate(runs):
    return analyze([io.StringIO("\n".join(map(json.dumps, run))) for run in runs])


class ScheduleComparisonTest(unittest.TestCase):
    def test_reports_different_probes(self):
        runs = inputs()
        for row in runs[1][1:]:
            row["probe"] += 1
        totals = evaluate(runs)
        self.assertFalse(totals["experts"][1024]["same_record"])
        self.assertTrue(totals["attention"][2048]["same_record"])

    def test_disallow_mixed_or_unstable_inputs(self):
        for key, value in (("binary", "different"), ("window", 32), ("mma_attention", 1)):
            runs = inputs()
            runs[3][0][key] = value
            with self.assertRaises(ValueError):
                evaluate(runs)
        runs = inputs()
        runs[1][-1]["trace"] = "different"
        with self.assertRaises(ValueError):
            evaluate(runs)
