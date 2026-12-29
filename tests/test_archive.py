import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from trepannink.__main__ import archive
from trepannink.engine import Record, ROW_BYTES
from trepannink.sampling import Settings


class ArchiveTest(unittest.TestCase):
    def row(self, step=0):
        digest = hashlib.sha256(struct.pack("<I", 42)).hexdigest()
        return Record(0, step, 0, digest, Settings(0), 1, .5, 0, bytes(ROW_BYTES), 1, "none")

    def test_read_without_pickle_and_no_overwrite(self):
        with TemporaryDirectory() as root:
            path = Path(root)/"case"
            result = archive(path, [42], [self.row()])
            self.assertEqual(result, json.loads((path/"complete.json").read_text()))
            self.assertEqual(result["output_sha256"], hashlib.sha256(bytes(4)).hexdigest())
            with np.load(path/"00000.npz", allow_pickle=False) as data:
                self.assertEqual(json.loads(data["meta"].item())["settings"]["temperature"], 0)
                self.assertEqual(data["passes_bf16"].tobytes()+data["logits"].tobytes(), bytes(ROW_BYTES))
            with self.assertRaises(FileExistsError):
                archive(path, [42], [self.row()])

    def test_bad_or_incomplete_stream_has_no_receipt(self):
        with TemporaryDirectory() as root:
            for i, rows in enumerate([[], [self.row(1)], [self.row(), self.row()]]):
                path = Path(root)/str(i)
                with self.assertRaises(ValueError):
                    archive(path, [42], rows)
                self.assertFalse((path/"complete.json").exists())
