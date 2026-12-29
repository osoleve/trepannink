"""Synthetic offline comparisons. No model imports or device dependencies."""

from contextlib import redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

from bench import compare


IDS = [142856, 178531]


def digest(ids):
    return hashlib.sha256(np.array(ids, "<u4").tobytes()).hexdigest()


def fixture(folder, pairs, backend=None, head_dtype=None):
    folder.mkdir()
    outputs, files, rng = [], hashlib.sha256(), random.Random(67)
    states = np.zeros((3, 2304), dtype="<u2")
    states[0] = 0x3f80 if backend == "native" else 0xbf80
    for step, (one, two) in enumerate(pairs):
        logits = np.full(compare.audit.VOCAB, -30., dtype="<f4")
        logits[17], logits[21] = one, two
        meta = dict(request=0, seed=67, step=step, position=len(IDS)+step-1,
                    settings=dict(temperature=0, top_p=1), uniform=rng.random(),
                    readout="cuda", intervention="private</script>", retained=1,
                    token=int(logits.argmax()), prefix_sha256=digest(IDS + outputs))
        if head_dtype:
            meta["head_dtype"] = head_dtype
        outputs.append(meta["token"])
        path = folder / f"{step:05d}.npz"
        np.savez(path, logits=logits, passes_bf16=states, meta=json.dumps(meta))
        files.update(hashlib.sha256(path.read_bytes()).digest())
    receipt = dict(steps=len(outputs), output_sha256=digest(outputs),
                   final_prefix_sha256=digest(IDS + outputs))
    if backend:
        receipt["source"] = dict(checkpoint="a"*64, backend=backend,
                                 requested_steps=len(outputs), records_sha256=files.hexdigest())
        if head_dtype:
            receipt["source"]["head_dtype"] = head_dtype
    (folder / "complete.json").write_text(json.dumps(receipt))
    return folder


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = fixture(self.root / "left-private", [(1, 1), (3, 1), (5, 4)], "native")
        self.b = fixture(self.root / "right-private", [(2, 0), (1, 2), (4, 5)], "reference")
        self.target = self.root / "private.html"

    def test_split_and_ties(self):
        data = compare.compare(self.a, self.b, IDS)
        self.assertEqual(data["split"], 1)
        self.assertEqual(data["names"], ["native", "reference"])
        first, split = data["rows"]
        self.assertEqual(first["winners"], [17, 17])
        self.assertEqual(first["ties"], [2, 1])
        self.assertEqual(first["gaps"], [0., 2.])
        self.assertEqual(split["ids"], [17, 21])
        self.assertEqual(split["scores"], [[3., 1.], [1., 2.]])
        self.assertEqual(split["gaps"], [2., 1.])
        self.assertAlmostEqual(split["tv"], 1/(1+np.exp(-2)) - 1/(1+np.exp(1)), places=7)
        self.assertAlmostEqual(split["passes"][0][0], -1.)
        self.assertEqual(split["passes"][0][1], 2.)
        self.assertEqual(split["passes"][1:], [[None, 0.], [None, 0.]])

    def test_agree_and_unequal_lengths(self):
        same = compare.compare(self.a, self.a, IDS)
        self.assertIsNone(same["split"])
        self.assertEqual(same["counts"], [3, 3])
        self.assertTrue(all(r["tv"] == 0 for r in same["rows"]))
        short = fixture(self.root / "short", [(2, 1)])
        partial = compare.compare(short, self.b, IDS)
        self.assertEqual(partial["counts"], [1, 3])
        self.assertIsNone(partial["split"])
        self.assertEqual(len(partial["rows"]), 1)
        self.assertEqual(partial["checkpoint"], "Checkpoint match unknown")

    def test_native_head_precision_and_legacy(self):
        low = fixture(self.root / "low", [(1, 1)], "native", "bfloat16")
        high = fixture(self.root / "high", [(1, 1.001)], "native", "float32")
        result = compare.write_report(low, high, IDS, self.target)
        self.assertEqual(result["head_dtypes"], ["bfloat16", "float32"])
        self.assertEqual(result["split"], 0)
        self.assertIn('"head_dtypes":["bfloat16","float32"]', self.target.read_text(encoding="utf-8"))
        mixed = compare.compare(self.a, high, IDS)
        self.assertEqual(mixed["head_dtypes"], [None, "float32"])

    def test_invalid_tail_and_wrong_prompt(self):
        with self.assertRaises(compare.audit.Invalid):
            compare.write_report(self.a, self.b, IDS[::-1], self.target)
        (self.b / "00002.npz").write_bytes(b"invalid")
        with self.assertRaises(compare.audit.Invalid):
            compare.write_report(self.a, self.b, IDS, self.target)
        self.assertFalse(self.target.exists())

    def test_cli_exclusive_numeric_only(self):
        args = [str(self.a), str(self.b), "--ids", *map(str, IDS), "--output", str(self.target)]
        self.assertEqual(compare.main(args), 0)
        page = self.target.read_text(encoding="utf-8")
        for secret in ["private</script>", "left-private", *map(str, IDS), "a"*64, "https://"]:
            self.assertNotIn(secret, page)
        self.assertIn("default-src 'none'", page)
        self.assertIn('"split":1', page)
        with redirect_stderr(io.StringIO()):
            self.assertEqual(compare.main(args), 1)
        self.assertEqual(self.target.read_text(encoding="utf-8"), page)
        with self.assertRaises(ValueError):
            compare.write_report(self.a, self.b, IDS, self.a / "inside.html")


if __name__ == "__main__":
    unittest.main()
