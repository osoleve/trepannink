"""Trace alignment, crossed timing windows and Last Note replay checks."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bench.direct_trace import DirectTrace
from bench.report_four import compare_builds, read_run
from bench.roof import four_attention as probe
from bench.roof.attention_report import RESULTS, summarize


class DirectWrites(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/"trial.bin"
        # Exercise block boundaries on all hosts. The real O_DIRECT path
        # runs separately on the benchmark filesystem.
        flag = patch.object(os, "O_DIRECT", getattr(os, "O_BINARY", 0), create=True)
        flag.start()
        self.addCleanup(flag.stop)

    def test_mixed_writes_and_close(self):
        writer = DirectTrace(self.path)
        expected = bytearray()
        for n in (1, 4095, 4096, 4097, probe.ROW_BYTES, 4, probe.ROW_BYTES, 4):
            chunk = (bytes(range(256)) * ((n+255)//256))[:n]
            self.assertEqual(writer.write(chunk), n)
            expected.extend(chunk)
            self.assertEqual(writer.pending, len(expected) % writer.BLOCK)
            self.assertEqual(self.path.stat().st_size % writer.BLOCK, 0)
        writer.close()
        writer.close()
        self.assertEqual(self.path.read_bytes(), expected)
        with self.assertRaises(FileExistsError):
            DirectTrace(self.path)
        self.assertEqual(self.path.read_bytes(), expected)
        with self.assertRaises(ValueError):
            writer.write(b"x")

    def test_empty_and_short(self):
        writer = DirectTrace(self.path)
        writer.close()
        self.assertEqual(self.path.read_bytes(), b"")
        writer = DirectTrace(self.path.with_suffix(".short"))
        writer.write(b"head")
        with patch("os.write", return_value=0), self.assertRaises(OSError):
            writer.write(bytes(writer.BLOCK))
        self.assertTrue(writer.failed)
        with self.assertRaises(ValueError):
            writer.write(b"z")
        writer.close()

    def test_partial_final_block_failure(self):
        writer = DirectTrace(self.path)
        writer.write(b"tail")
        with patch("os.write", side_effect=OSError("full")), self.assertRaises(OSError):
            writer.close()
        self.assertIsNone(writer.fd)
        self.assertTrue(writer.buf.closed)


class Crossed(unittest.TestCase):
    def test_balance(self):
        self.assertEqual(probe.BLOCK*len(probe.ORDER), probe.STEPS)
        for order in (*probe.ORDER, *zip(*probe.ORDER)):
            self.assertCountEqual(order, range(4))
        self.assertCountEqual([(i, j) for row in probe.ORDER for i, j in zip(row, row[1:])],
                              [(i, j) for i in range(4) for j in range(4) if i != j])

    def test_detect_corrupt_samples(self):
        with (TemporaryDirectory() as tmp, patch.object(probe, "BLOCK", 2),
              patch.object(probe, "ROW_BYTES", 3)):
            folder = Path(tmp)
            trials, payloads = [], []
            for i in range(4):
                data = bytes([i])*3
                payloads.append(sha256(data*2).hexdigest())
            for k, arm in enumerate(probe.ARMS):
                trace = []
                for i in range(4):
                    record = (bytes([i])*3+b"1234")*2
                    (folder/f"{4*k+i:04d}.bin").write_bytes(record)
                    trace.append(sha256(record).hexdigest())
                trials.append(dict(arm=arm, request=4*k, trace=trace))
            probe.verify(folder, trials, payloads)
            with self.assertRaisesRegex(ValueError, "serial"):
                probe.verify(folder, trials, payloads[::-1])
            (folder/"0000.bin").write_bytes((bytes(3)+b"1235")*2)
            with self.assertRaisesRegex(ValueError, "capture"):
                probe.verify(folder, trials, payloads)


class RecordedAttention(unittest.TestCase):
    def test_profile(self):
        profile = json.loads((RESULTS/"four-attention-profile.json").read_bytes())
        source = json.loads((RESULTS/"four-fork-routes.json").read_bytes())
        self.assertEqual(profile["fixture"], source["fixture"])
        self.assertEqual(profile["payload_sha256"], source["results"]["recorded"]["payload_sha256"])
        self.assertEqual(len(profile["kernels"]), 7)
        for group in profile["kernels"].values():
            self.assertEqual(group["count"], profile["steps"]*48)
            self.assertGreater(group["ns"], 0)

    def test_combinations(self):
        trials = json.loads((RESULTS/"four-attention-windows.json").read_bytes())
        serial = json.loads((RESULTS/"four-fork-routes.json").read_bytes())
        rates = summarize(trials, serial)
        self.assertEqual(set(rates), set(probe.ARMS))
        self.assertEqual(sum(t["steps"] for t in trials["trials"]), 1200)
        for change in (dict(arm="unknown"), dict(trace=["wrong"]*4), dict(steps=80),
                       dict(lane_ns=0), dict(arm="current"), dict(request=0)):
            corrupted = deepcopy(trials)
            corrupted["trials"][0].update(change)
            with self.assertRaises(ValueError):
                summarize(corrupted, serial)

    def test_counter_windows(self):
        counters = json.loads((RESULTS/"four-attention-decode.json").read_bytes())
        run = read_run(RESULTS/"four-attention.jsonl")[0]
        routes = json.loads((RESULTS/"four-fork-routes.json").read_bytes())
        self.assertEqual(counters["build"], run["build"])
        self.assertTrue(counters["direct_trace"])
        self.assertEqual(counters["fixture"], run["fixture"])
        self.assertEqual(counters["payload_sha256"], routes["results"]["recorded"]["payload_sha256"])
        self.assertEqual([r["first"] for r in counters["windows"]], [5, 105, 205])
        for w in counters["windows"]:
            self.assertNotIn("counter_error", w)
            self.assertEqual(w["steps"], 100)
            self.assertTrue(0 < w["lane_ns"] <= w["elapsed_ns"])
            self.assertTrue(0 < w["max_bin_ns"] <= 3_000_000)
            self.assertGreater(min(w["read"], w["write"], w["bins"]), 0)

    def test_trace_match(self):
        run = RESULTS/"four-attention.jsonl"
        self.assertTrue(read_run(run)[0]["direct_trace"])
        cmp = compare_builds(RESULTS/"four-projection.jsonl", run)
        self.assertEqual(cmp["same_prefix_length"],
                         dict(requests=156, generated=31322, same_trace=156, same_output=156))
        self.assertEqual(cmp["changed_prefix_length"]["requests"], 0)
        live = json.loads((RESULTS/"four-attention-live-comparison.json").read_bytes())
        self.assertEqual(live["previous"], live["current"])
        for key, name in (("previous", "four-projection"), ("current", "four-attention")):
            with (RESULTS/(name+"-live.jsonl")).open() as f:
                meta = json.loads(next(f))
            self.assertEqual(meta.get("direct_trace", False), key == "current")
            for field in ("fixture", "calls", "generated"):
                self.assertEqual(live[key][field], meta[field])
