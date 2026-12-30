"""Host-side output-axis invariants and opt-in integration with the pinned tokenizer."""
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from trepannink.__main__ import archive
from trepannink.batch import _Job
from trepannink.engine import Record, ROW_BYTES, VOCAB, row_bytes
from trepannink.observe import observe
from trepannink.native import select
from trepannink.output import Ink88591, ROWS, SIDECAR, SHA256, _keep
from trepannink.sampling import Settings


def example():
    # Exercise an axis with a large hole and the real protected tail.
    ids = np.r_[np.arange(ROWS-60), np.arange(VOCAB-60, VOCAB)].astype("<u4")
    with patch("trepannink.output.SHA256", sha256(ids.tobytes()).hexdigest()):
        return Ink88591(ids.tobytes())


class OutputTests(TestCase):
    def test_rule_is_over_bytes_of_a_whole_token(self):
        for text in [" text", " §", " →", " ≠", "—", "’", "\u23ff"]:
            self.assertTrue(_keep(text.encode()))
        for text in ["é", "aЖ", "×", "🚄", "\u2400"]:
            self.assertFalse(_keep(text.encode()))
        self.assertTrue(all(_keep(bytes([i])) for i in range(256)))
        self.assertFalse(_keep(b"\xe2\x86"))
        self.assertFalse(_keep(b"a\xff"))

    def test_map_integrity(self):
        with self.assertRaises(ValueError):
            Ink88591(bytes(ROWS*4))
        m = example()
        self.assertEqual(m.token(ROWS-1), VOCAB-1)
        self.assertEqual(m.index(VOCAB-1), ROWS-1)
        with self.assertRaises(ValueError):
            m.index(120000)
        with self.assertRaises(ValueError):
            m.token(-1)
        self.assertFalse(m.ids.flags.writeable)
        self.assertEqual(row_bytes(None), ROW_BYTES)
        self.assertEqual(row_bytes(m), 431944)

    def test_original_ids_after_sampling_and_in_observations(self):
        m = example()
        z = np.full(ROWS, -100, dtype="<f4")
        z[-2:] = (8, 12)
        payload = bytes(13824) + z.tobytes()
        job = _Job([150000], 2, Settings(.65,.95), 77, 9,
                   lambda scores,u,cfg: (len(scores)-2,2), output_map=m)
        row = job.accept((VOCAB-1,payload))
        self.assertEqual(row.token, VOCAB-2)
        self.assertEqual(job.token, VOCAB-2)
        frame = observe(row)
        self.assertEqual(frame["top2_ids"], [VOCAB-1,VOCAB-2])
        self.assertEqual(frame["chosen_rank"], 2)
        self.assertEqual(frame["token"], VOCAB-2)
        self.assertEqual(frame["output_rows"], ROWS)
        self.assertEqual(row.arrays()[1][row.score_index(VOCAB-2)], 8)
        following = job.accept((VOCAB-1,payload))
        self.assertEqual(following.prefix_sha256,sha256(struct.pack("<II",150000,VOCAB-2)).hexdigest())
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)/"record"
            result = archive(directory, job.ids, [row,following])
            self.assertEqual(result["output_rows"], ROWS)
            self.assertEqual((directory/SIDECAR).read_bytes(),m.ids.tobytes())
            with np.load(directory/"00000.npz") as data:
                self.assertEqual(data["logits"].shape,(ROWS,))
                self.assertEqual(json.loads(str(data["meta"]))["token"], VOCAB-2)

    def test_sampling_matches_mask_before_normalization(self):
        # Work in original token space. The omitted logit wins without masking.
        m = example()
        logits = np.full(VOCAB, -100, dtype='<f4')
        logits[[2, VOCAB-4, VOCAB-3, VOCAB-1, 130000]] = [8, 8, 7.5, 7, 50]
        compact = logits[m.ids]
        settings = Settings(.65, .95)
        self.assertEqual(select(logits, .7, settings)[0], 130000)
        mask = np.zeros(VOCAB, dtype=bool)
        mask[m.ids] = True
        full = np.where(mask, logits.astype(np.float64), -np.inf)
        weights = np.exp((full - full.max()) / settings.temperature)
        ids = np.argsort(-weights, kind="stable")
        cdf = np.cumsum(weights[ids]) / weights.sum()
        k = np.searchsorted(cdf, settings.top_p) + 1
        for u in (0., .55, .83, .99):
            chosen, retained = select(compact, u, settings)
            self.assertEqual(retained, k)
            self.assertEqual(m.token(chosen), ids[np.searchsorted(cdf[:k]/cdf[k-1], u, side="right")])
        job = _Job([130000], 1, settings, 4, 12, None, output_map=m)
        result = observe(job.accept((2, bytes(13824) + compact.tobytes())))
        self.assertEqual(result["top2_ids"], [2, VOCAB-4])
        # The observation is the raw log probability, before temperature or top-p.
        raw = np.exp(full - full.max())
        self.assertAlmostEqual(result["chosen_logprob"], np.log(raw[result["token"]]/raw.sum()))

    def test_greedy_already_has_original_id(self):
        job = _Job([120000], 1, Settings(0), 77, 0, None, output_map=example())
        self.assertEqual(job.accept((VOCAB-1, bytes(431944))).token, VOCAB-1)

    @skipUnless(os.environ.get("INK_TOKENIZER"), "set INK_TOKENIZER to the pinned tokenizer.json")
    def test_real_table(self):
        m = Ink88591.from_tokenizer(Path(os.environ["INK_TOKENIZER"]))
        self.assertEqual(sha256(m.ids.tobytes()).hexdigest(), SHA256)
        self.assertEqual(m.token(m.index(151239)),151239)
        np.testing.assert_array_equal(m.ids[:256],np.arange(256))
        np.testing.assert_array_equal(m.ids[-60:],np.arange(199998,200058))
