"""Synthetic target state and DSpark faults. No GPU, checkpoint or Torch."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from trepannink.engine import WIDTH
from trepannink.native import Decoder
from trepannink.speculative import generate


class Target(Decoder):
    """Keep the real native generate loop as the serial oracle."""

    def __init__(self):
        self._active = False
        self.capacity = 128
        self.paired_prefill = self.block_prefill = False
        self.scratch = np.empty((2, 4, WIDTH), np.uint16)
        self.reset()

    def reset(self):
        self._live = ()
        self.consumed = []
        self.pairs = []
        self.tap_counts = []

    def _consume(self, token, request, step, slot):
        self.scratch[slot].fill(token)
        self.consumed.append(token)
        return token + 1, repr((request, step, self.consumed)).encode()

    def _step(self, token, *, request=0, step=0, predict=True, **kwargs):
        self.count = 1
        decision = self._consume(token, request, step, 0)
        return (*decision, None) if predict else (None, None, None)

    def _verify_pair(self, token, guess, request, step):
        self.pairs.append((step, token, guess))
        first = self._consume(token, request, step, 0)
        self.count = 1
        if first[0] != guess:
            # An uncommitted wrong candidate must not reach draft history.
            self.scratch[1].fill(guess)
            return [first]
        self.count = 2
        return [first, self._consume(guess, request, step+1, 1)]

    def _last_taps(self, count):
        if count != self.count:
            raise AssertionError("wrong number of committed taps")
        self.tap_counts.append(count)
        return self.scratch[:count]


class Draft:
    def __init__(self, fault=None):
        self.anchors = []
        self.fault = fault

    def propose(self, taps, anchor):
        if taps.shape[1:] != (4, WIDTH) or taps.dtype != np.uint16 or not taps.flags.c_contiguous:
            raise AssertionError("wrong proposer input layout")
        history = [3, 8, *range(10, anchor)]
        np.testing.assert_array_equal(taps, np.broadcast_to(np.array(history)[:, None, None], taps.shape))
        self.anchors.append(anchor)
        ids = np.arange(anchor+1, anchor+8, dtype=np.int64)
        if self.fault is not None and len(self.anchors) == 1:
            ids[self.fault:] = 777
        return ids, None


class SpeculativeTest(TestCase):
    prompt = [3, 8, 10]

    def compare(self, steps, draft, stop_ids=()):
        opts = dict(steps=steps, request=12345, seed=-891, stop_ids=stop_ids)
        baseline = Target()
        expected = list(baseline.generate(self.prompt, **opts))
        target = Target()
        actual = list(generate(target, draft, self.prompt, **opts))
        self.assertEqual(actual, expected)
        self.assertEqual(target.consumed, baseline.consumed)
        self.assertFalse(target._active)
        return target

    def test_entire_block_and_reproposal(self):
        draft = Draft()
        target = self.compare(17, draft)
        self.assertEqual(draft.anchors, [11, 19])
        self.assertEqual([i for i, _, _ in target.pairs], list(range(1, 17, 2)))
        self.assertIn(2, target.tap_counts)

    def test_mismatch_at_each_offset(self):
        for offset in range(7):
            with self.subTest(offset=offset):
                draft = Draft(offset)
                target = self.compare(13, draft)
                self.assertEqual(draft.anchors[:2], [11, 12+offset])
                self.assertNotIn(777, target.consumed)

    def test_stop_on_anchor_guess_second_or_rejection(self):
        for stop in range(11, 22):
            for fault in (None, 0, 1):
                with self.subTest(stop=stop, fault=fault):
                    target = self.compare(16, Draft(fault), (stop,))
                    self.assertNotIn(stop, target.consumed)

    def test_no_pair_beyond_budget(self):
        for steps in range(1, 15):
            draft = Draft()
            target = self.compare(steps, draft)
            self.assertTrue(all(i+1 < steps for i, _, _ in target.pairs))
            if steps < 3:
                self.assertFalse(draft.anchors)
                self.assertFalse(target.tap_counts)

    def test_context_fallback(self):
        for limit in (2, 3, 4, 5):
            with patch("trepannink.speculative.MAX_CONTEXT", limit):
                draft = Draft()
                target = self.compare(16, draft)
                self.assertEqual(draft.anchors, [] if limit < 3 else [11])
                self.assertTrue(all(i+2 <= limit for i, _, _ in target.pairs))
                self.assertEqual(target.consumed[-1], 25)

    def test_close_and_proposal_error_release_target(self):
        target = Target()
        active = generate(target, Draft(), self.prompt, steps=9)
        next(active)
        next(active)
        with self.assertRaises(RuntimeError):
            next(generate(target, Draft(), self.prompt, steps=9))
        active.close()
        self.assertFalse(target._active)
        with patch.object(Draft, "propose", return_value=([-1], None)):
            with self.assertRaises(ValueError):
                list(generate(target, Draft(), self.prompt, steps=9))
        self.assertFalse(target._active)
        self.assertFalse(target.pairs)
        self.assertEqual(len(list(generate(target, Draft(), self.prompt, steps=9))), 9)

    def test_bad_inputs_before_reset(self):
        target = Target()
        target.consumed = [99]
        for ids, steps in [([], 3), ([True], 3), ([1], 0), ([1], 129), ([-1], 3)]:
            with self.assertRaises(ValueError):
                next(generate(target, Draft(), ids, steps=steps))
        self.assertEqual(target.consumed, [99])
