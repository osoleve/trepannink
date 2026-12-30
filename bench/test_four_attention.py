"""Trace alignment, crossed timing windows and Last Note replay checks."""
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bench.direct_trace import DirectTrace
from bench.roof import four_attention as probe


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
