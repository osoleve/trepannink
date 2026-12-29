"""Check the prefill comparison fails on missing trials or changed predictions."""
from io import StringIO
import json
import unittest

from bench.prefill import prompt
from bench.score_prefill import compare
from bench.token_stream import digest


def fixture():
    rows = [dict(capacity=2049, repeats=1, model_config="m")]
    for trial, lengths in ((-1, (2048, 1024)), (0, (1024, 2048))):
        for n in lengths:
            rows.append(dict(length=n, prompt=digest(prompt()[:n]), repeat=trial,
                             ns=10**9 if trial == 0 else 20*10**9, trace="a", probe=11))
    return rows


def stream(rows):
    return StringIO("\n".join(map(json.dumps, rows)))


class PrefillTests(unittest.TestCase):
    def test_warmup_excluded(self):
        old, new = fixture(), fixture()
        new[-1]["ns"] //= 2
        report = compare(stream(old), stream(new))
        self.assertEqual(report[1024]["current_ids_s"], 1024)
        self.assertEqual(report[2048]["current_ids_s"], 4096)
        self.assertEqual(report[2048]["speedup"], 2)

    def test_invalid_or_changed(self):
        for bad in ("missing", "prompt", "unstable", "probe", "config", "order", "zero"):
            rows = fixture()
            if bad == "missing":
                rows.pop()
            if bad == "prompt":
                rows[-1]["prompt"] = digest(prompt()[::-1])
            if bad == "unstable":
                rows[-1]["trace"] = "b"
            if bad == "probe":
                for row in rows[1:]:
                    row["probe"] += 1
            if bad == "config":
                rows[0]["model_config"] = "other"
            if bad == "order":
                rows.reverse()
                rows.insert(0, rows.pop())
            if bad == "zero":
                rows[-1]["ns"] = 0
            with self.subTest(bad), self.assertRaises(ValueError):
                compare(stream(fixture()), stream(rows))
