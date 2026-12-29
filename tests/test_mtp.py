import os
import unittest

import numpy as np

from bench.mtp import measure
from trepannink.engine import VOCAB, WIDTH
from trepannink.mtp import Proposer, debug_taps, _attention, _bf, _gate, _rope


class DraftTest(unittest.TestCase):
    def test_taps(self):
        states = np.broadcast_to(np.arange(338, dtype=np.uint16)[:, None], (338, WIDTH))
        taps = debug_taps(states)
        self.assertEqual(taps.shape, (4, WIDTH))
        self.assertEqual(taps[:, 0].tolist(), [35, 161, 287, 337])
        with self.assertRaises(ValueError):
            debug_taps(states[:-1])

    def test_gate_and_bf16_rounding(self):
        half = 2**-8
        values = np.array([1 + half, 1 + 3*half, -1 - half], np.float32)
        self.assertEqual(_bf(values).tolist(), [1, 1 + 4*half, -1])
        raw = np.array([0., 0., 1., -1., -1., 0.], np.float32)
        state, latent = _gate(raw, np.array([.5, -.5], np.float32))
        np.testing.assert_array_equal(state, [.6328125, -.6328125])
        np.testing.assert_array_equal(latent, [-.76171875, 0.])

    def test_rope_split_halves(self):
        x = np.zeros((2, 1, 128), np.float32)
        x[:, :, 0] = 1
        rotated = _rope(x, 0)
        np.testing.assert_array_equal(rotated[0], x[0])
        np.testing.assert_array_equal(rotated[1, 0, [0, 64]], _bf([np.cos(1), np.sin(1)]))

    def test_bidirectional_grouped_attention(self):
        rng = np.random.default_rng(17)
        q = rng.normal(size=(8, 24, 128)).astype(np.float32)
        k, v = rng.normal(size=(2, 13, 8, 128)).astype(np.float32)
        out = _attention(q, k, v).reshape(8, 24, 128)
        for t, h in ((0, 0), (2, 4), (7, 23)):
            scores = k[:, h // 3].astype(np.float64) @ q[t, h] / np.sqrt(128)
            weights = np.exp(scores)
            expected = weights @ v[:, h // 3] / weights.sum()
            np.testing.assert_allclose(out[t, h], expected, rtol=.004, atol=1e-6)

    def test_validation(self):
        proposer = object.__new__(Proposer)
        for x, anchor in [(np.zeros((3, 3, WIDTH), np.uint16), 0),
                          (np.zeros((3, 4, WIDTH), np.uint16), VOCAB),
                          (np.full((3, 4, WIDTH), np.nan, np.float32), 0)]:
            with self.assertRaises(ValueError):
                proposer.propose(x, anchor)

    def test_target_only_advances(self):
        seen = []
        contexts = []

        class Decoder:
            def reset(self):
                seen.clear()

            def step(self, token, predict=True, debug=True):
                seen.append(token)
                return token + 1, None, np.broadcast_to(np.uint16(token), (338, WIDTH))

        class Draft:
            def propose(self, taps, anchor):
                contexts.append((taps[:, 0, 0].tolist(), anchor))
                ids = np.arange(anchor+1, anchor+8)
                if len(contexts) == 1:
                    ids[2] = 99
                return ids, None

        rows = measure(Decoder(), Draft(), [1, 2], 2)
        self.assertEqual([row["accepted_prefix"] for row in rows], [2, 7])
        self.assertEqual(contexts, [([1, 2], 3), ([1, 2, 3, 4, 5], 6)])
        self.assertEqual(seen, list(range(1, 14)))

    @unittest.skipUnless(os.getenv("TREPANNINK_MTP_MODEL"), "opt-in release checkpoint test")
    def test_release_repeat(self):
        proposer = Proposer(os.environ["TREPANNINK_MTP_MODEL"])
        taps = np.random.default_rng(135).standard_normal((5, 4, WIDTH)).astype(np.float32)
        ids, scores = proposer.propose(taps, 42)
        self.assertEqual(scores.shape, (7, VOCAB))
        self.assertLessEqual(np.abs(scores).max(), 30.)
        np.testing.assert_array_equal(ids, scores.argmax(axis=1))
        np.testing.assert_array_equal(scores, proposer.propose(taps, 42)[1])
