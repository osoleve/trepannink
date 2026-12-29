"""Host-only checks for the two measured schedules and trace equality."""
import io
from contextlib import redirect_stdout
from types import SimpleNamespace
import unittest

from bench.speed_check import compare, measure, separate


class FakeDecoder:
    def __init__(self, name, calls, *, corrupt=None):
        self.name, self.calls, self.corrupt = name, calls, corrupt
        self.prefix = None

    def __enter__(self):
        self.calls.append("open " + self.name)
        return self

    def __exit__(self, *exc):
        self.calls.append("close " + self.name)

    def save_prefix(self, ids):
        self.prefix = ids

    def generate(self, ids, *, steps, reuse, stop_ids, **opts):
        if reuse and ids[:-1] != self.prefix:
            raise AssertionError("warm run without prefix")
        if stop_ids:
            raise AssertionError("early stop enabled")
        self.calls.append(self.name + (" lookup" if opts.get("lookahead") else " queued"))
        for i in range(steps):
            if self.corrupt == "short" and i == steps-1:
                return
            yield SimpleNamespace(step=i, position=len(ids)-1+i,
                                  token=5 if self.corrupt == "token" else 6,
                                  payload=b"z" if self.corrupt == "payload" else b"a")


class ScheduleTest(unittest.TestCase):
    cases = [("sample", [7, 8, 9], 3, True)]

    def test_separate_releases_first_decoder(self):
        calls = []
        with redirect_stdout(io.StringIO()):
            separate(lambda: FakeDecoder("a", calls), lambda: FakeDecoder("b", calls),
                     self.cases, repeats=1)
        self.assertEqual(calls, ["open a", "a queued", "a queued", "close a", "open b",
                                 "b queued", "b queued", "b lookup", "b lookup", "close b"])

    def test_order_rotates_after_warmup(self):
        calls = []
        with redirect_stdout(io.StringIO()):
            compare(FakeDecoder("a", calls), FakeDecoder("b", calls), self.cases)
        group = ["a queued", "b queued", "b lookup"]
        self.assertEqual(calls, group + group + group[1:] + group[:1] + group[2:] + group[:2])

    def test_corrupt_trace_fails_in_both_schedules(self):
        for corrupt in ("token", "payload"):
            a, b = FakeDecoder("a", []), FakeDecoder("b", [], corrupt=corrupt)
            with redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "trace mismatch"):
                    compare(a, b, self.cases)
                with self.assertRaisesRegex(RuntimeError, "trace mismatch"):
                    separate(lambda: a, lambda: b, self.cases)

    def test_truncation(self):
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            measure(FakeDecoder("a", [], corrupt="short"), [4], 2, False, {})
