"""Host checks, plus opt-in full trace comparison on a GB10."""
import ctypes as C
from hashlib import sha256
import os
import unittest
from unittest.mock import Mock

from trepannink.engine import ROW_BYTES, VOCAB
from trepannink.lanes import Lanes, _Slot
from trepannink.native import Decoder


def _fake():
    d = Mock(handle=1, capacity=8, _active=False, _prefix=None, row_bytes=ROW_BYTES)

    def run(handle, slots):
        for slot in slots:
            if slot.record:
                slot.selected = slot.token + 1
                C.c_uint32.from_address(slot.record).value = slot.token
        return 0

    d.lib.ink_lanes_step.side_effect = run
    d._verified.side_effect = lambda token, row: C.c_uint32.from_buffer_copy(row).value
    return Lanes(d), d


class LaneTests(unittest.TestCase):
    def test_partial_tile_options_before_open(self):
        for wide, nvfp4, mma, partial in ((None, False, False, True), (32, True, True, True),
                                         (64, True, False, True), (64, False, True, True),
                                         (64, True, True, 1)):
            with self.subTest(window=wide, quantized=nvfp4, attention=mma, partial=partial):
                with self.assertRaisesRegex(ValueError, "partial tiles"):
                    Decoder("unused", 2048, block_prefill=True, prefill_window=wide,
                            nvfp4_prefill=nvfp4, mma_attention=mma, partial_tiles=partial)

    def test_linear_continuation_options_before_open(self):
        for window, partial, linear in ((None, False, True), (2048, False, True),
                                        (128, True, True), (256, True, 1)):
            with self.subTest(window=window), self.assertRaisesRegex(ValueError, "linear continuations"):
                Decoder("unused", 2048, block_prefill=True, prefill_window=window,
                        nvfp4_prefill=bool(window), mma_attention=True, partial_tiles=partial,
                        linear_continuations=linear)

    @unittest.skipUnless(os.getenv("TREPANNINK_FOUR_MODEL"), "opt-in wide continuation check")
    def test_linear_continuations_after_restore(self):
        with Decoder(os.environ["TREPANNINK_FOUR_MODEL"], 4096, head_dtype="float32",
                     block_prefill=True, release_file_cache=True, prefill_window=2048,
                     mma_attention=True, nvfp4_prefill=True, row_major_experts=True,
                     compact_decode=True, partial_tiles=True, linear_continuations=True) as d:
            ids = [(i*457+13) % 31001 for i in range(4096)]
            cases = [(33, 255), (1023, 256), (1023, 257), (2047, 2048)]
            expected = []
            for start, count in cases:
                d.reset()
                d._prefill(ids[:start])
                d._prefill(ids[start:start+count])
                token, payload = d.step(99)[:2]
                expected.append((token, sha256(payload).digest()))
            d.reset()
            lanes = Lanes(d, 4)
            for i, (start, count) in enumerate(cases):
                lanes.prefill(i, ids[:start], i)
                lanes.checkpoint(i, fork=True)
                for req in (i, i+10):
                    if req != i:
                        lanes.restore(i, req, fork=True)
                    lanes.prefill(i, ids[start:start+count], req)
                    lanes.checkpoint(i)
                    token, payload = lanes.step({i: (99, req, 0, True)})[i]
                    self.assertEqual((token, sha256(payload).digest()), expected[i])
                lanes.restore(i, i+20)
                token, payload = lanes.step({i: (99, i+20, 0, True)})[i]
                self.assertEqual((token, sha256(payload).digest()), expected[i])

    @unittest.skipUnless(os.getenv("TREPANNINK_FOUR_MODEL"), "opt-in wide tail check")
    def test_partial_tile_device(self):
        # Alternate aligned and partial shapes which used to share a graph
        # index. Include a continuation across a wrap in the sliding cache.
        with Decoder(os.environ["TREPANNINK_FOUR_MODEL"], 2048, head_dtype="float32",
                     block_prefill=True, release_file_cache=True, prefill_window=1024,
                     mma_attention=True, nvfp4_prefill=True, row_major_experts=True,
                     compact_decode=True, partial_tiles=True) as d:
            ids = [(i*997+23) % 31001 for i in range(2048)]
            chunks = [(64, 97), (65, 96), (129, 143), (1023, 33), (513, 1024, 510)]
            ref = []
            for sizes in chunks:
                d.reset()
                start = 0
                for n in sizes:
                    d._prefill(ids[start:start+n])
                    start += n
                ref.append(d.step(99)[:2])
            d.reset()
            lanes = Lanes(d, 4)
            for i, sizes in enumerate(chunks):
                slot = i % 4
                lanes.reset(slot)
                start = 0
                for n in sizes:
                    lanes.prefill(slot, ids[start:start+n], i)
                    start += n
                self.assertEqual(lanes.prefix(slot), tuple(ids[:start]))
                lanes.checkpoint(slot)
                for req in (i, i+10):
                    if req != i:
                        lanes.restore(slot, req)
                    got = lanes.step({slot: (99, req, 0, True)})[slot]
                    self.assertEqual((got[0], sha256(got[1]).digest()),
                                     (ref[i][0], sha256(ref[i][1]).digest()))

    def test_compact_options_before_open(self):
        for cap, row_major, compact in ((2048, False, True), (16385, True, True), (2048, True, 1)):
            with self.subTest(cap=cap, mode=compact), self.assertRaisesRegex(ValueError, "compact decode"):
                Decoder("unused", cap, block_prefill=True, prefill_window=2048,
                        nvfp4_prefill=True, row_major_experts=row_major, compact_decode=compact)

    @unittest.skipUnless(os.getenv("TREPANNINK_FOUR_MODEL"), "opt-in packed cache and scale check")
    def test_compact_device(self):
        from bench.check_four import verify
        with Decoder(os.environ["TREPANNINK_FOUR_MODEL"], 4096, head_dtype="float32",
                     block_prefill=True, release_file_cache=True, prefill_window=2048,
                     mma_attention=True, nvfp4_prefill=True, row_major_experts=True,
                     compact_decode=True) as d:
            lanes = verify(d)
            # Decode across the ring boundary, checkpoint an encoded slot,
            # overwrite the complete sliding cache, then branch twice.
            lane = 2
            lanes.prefill(lane, list(range(1023)), 42)
            lanes.step({lane: (9, 42, 0, True)})
            lanes.checkpoint(lane, fork=True)
            lanes.step({lane: (10, 42, 1, True)})
            lanes.checkpoint(lane)
            reference = lanes.step({lane: (11, 42, 2, True)})
            lanes.prefill(lane, list(range(1300)), 42)
            lanes.restore(lane, 43)
            self.assertEqual(reference, lanes.step({lane: (11, 43, 0, True)}))
            lanes.restore(lane, 44, fork=True)
            self.assertFalse(lanes.saved(lane))
            lanes.step({lane: (10, 44, 0, False)})
            self.assertEqual(reference, lanes.step({lane: (11, 44, 0, True)}))

    def test_four_sparse_mixed_and_snapshots(self):
        _, d = _fake()
        del d.lib.ink_four_begin  # older decoder ABI
        d.lib.ink_four_step.side_effect = d.lib.ink_lanes_step.side_effect
        lanes = Lanes(d, width=4)
        for i in range(4):
            lanes.prefill(i, [10+i], i)
            lanes.checkpoint(i)
        self.assertEqual(lanes.step({i: (20+i, i, 0, i != 1) for i in range(4)}),
                         {0: (21, 20), 1: None, 2: (23, 22), 3: (24, 23)})
        self.assertEqual(lanes.step({3: (4, 3, 1, True), 1: (5, 1, 0, True)}),
                         {1: (6, 5), 3: (5, 4)})
        with self.assertRaisesRegex(ValueError, "already bound"):
            lanes.restore(0, 3)
        lanes.restore(3, 42)
        self.assertEqual(lanes.prefix(3), (13,))
        self.assertEqual(lanes.prefix(1), (11, 21, 5))
        lanes.reset(2)
        self.assertEqual(lanes.saved(2), ())
        self.assertEqual(lanes.saved(1), (11,))
        with self.assertRaises(ValueError):
            lanes.restore(2, 8)
        with self.assertRaises(ValueError):
            lanes.prefill(4, [10], 8)
        d.lib.ink_four_enable.assert_called_once_with(d.handle)
        self.assertEqual(d.lib.ink_four_step.call_count, 2)

    def test_four_borrow_owns_payload_before_release(self):
        _, d = _fake()
        d.row_bytes = 4
        ring = C.c_uint32()

        def peek(handle, ref):
            slot = C.cast(ref, C.POINTER(_Slot)).contents
            ring.value = slot.token
            slot.record = C.addressof(ring)
            slot.selected = slot.token + 1
            return 0

        d.lib.ink_four_peek.side_effect = peek
        d.lib.ink_four_release.side_effect = lambda handle: setattr(ring, "value", 99)
        d._verified.side_effect = lambda token, payload: payload
        lanes = Lanes(d, 4)
        result = lanes.step({2: (5, 9, 0, True), 1: (7, 8, 0, True), 3: (2, 4, 0, False)})
        lanes.step({1: (8, 8, 1, True)})
        self.assertEqual(result, {1: (8, bytes(C.c_uint32(7))), 2: (6, bytes(C.c_uint32(5))), 3: None})
        self.assertIs(type(result[1][1]), bytes)
        self.assertEqual(d.lib.ink_four_release.call_count, 3)
        self.assertEqual(ring.value, 99)
        d._verified.side_effect = RuntimeError("corrupt trace")
        with self.assertRaisesRegex(RuntimeError, "corrupt trace"):
            lanes.step({2: (9, 9, 1, True)})
        self.assertEqual(d.lib.ink_four_release.call_count, 4)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            lanes.prefix(1)

    @unittest.skipUnless(os.getenv("TREPANNINK_FOUR_MODEL"), "opt-in four-lane CUDA test")
    def test_four_device(self):
        from bench.check_four import verify
        with Decoder(os.environ["TREPANNINK_FOUR_MODEL"], 2048, head_dtype="float32",
                     block_prefill=True, release_file_cache=True, prefill_window=2048,
                     mma_attention=True, nvfp4_prefill=True, row_major_experts=True) as d:
            verify(d)

    @unittest.skipUnless(os.getenv("TREPANNINK_FOUR_MODEL"), "opt-in wide CUDA lane test")
    def test_repeated_restore_after_full_window_overwrite(self):
        for width in (2, 4):
            with self.subTest(width=width), Decoder(
                    os.environ["TREPANNINK_FOUR_MODEL"], 4096, block_prefill=True,
                    release_file_cache=True, head_dtype="float32", prefill_window=2048,
                    mma_attention=True, nvfp4_prefill=True, row_major_experts=width == 4) as d:
                lengths = [2049, 2130, 1111, 32][:width]
                prompts = [[((i+1)*247+t*193) % 99003 for t in range(n)]
                           for i, n in enumerate(lengths)]
                expected = []
                for i, ids in enumerate(prompts):
                    d.reset()
                    d._prefill(ids)
                    token, payload, _ = d.step(i+22)
                    expected.append((token, sha256(payload).digest()))
                d.reset()
                lanes = Lanes(d, width)
                for i, ids in enumerate(prompts):
                    lanes.prefill(i, ids, i)
                    lanes.checkpoint(i)
                for base in (0, 10, 20):
                    if base:
                        for i in range(width):
                            lanes.prefill(i, list(range(1300)), base-10+i)
                            lanes.restore(i, base+i)
                    out = lanes.step({i: (i+22, base+i, 0, True) for i in range(width)})
                    for i in range(width):
                        token, payload = out[i]
                        self.assertEqual((token, sha256(payload).digest()), expected[i])
                # Restoring an ancestor discards the descendant. Its
                # full-attention rows may be overwritten on the next step.
                for i in range(width):
                    lanes.restore(i, 30+i)
                    lanes.checkpoint(i, fork=True)
                    lanes.prefill(i, list(range(1100)), 30+i)
                    lanes.checkpoint(i)
                    lanes.restore(i, 40+i, fork=True)
                    self.assertFalse(lanes.saved(i))
                    with self.assertRaises(ValueError):
                        lanes.restore(i, 50+i)
                out = lanes.step({i: (i+22, 40+i, 0, True) for i in range(width)})
                for i, (token, payload) in out.items():
                    self.assertEqual((token, sha256(payload).digest()), expected[i])

    def test_parent_and_child_checkpoint_lifetime(self):
        lanes, d = _fake()
        lanes.prefill(0, [1, 2], 1)
        lanes.checkpoint(0, fork=True)
        lanes.prefill(0, [3, 4], 1)
        lanes.checkpoint(0)
        lanes.restore(0, 2)
        self.assertEqual(lanes.saved(0, fork=True), (1, 2))
        lanes.restore(0, 3, fork=True)
        self.assertEqual(lanes.prefix(0), (1, 2))
        self.assertEqual(lanes.saved(0), ())
        lanes.prefill(0, [5], 3)
        with self.assertRaises(ValueError):
            lanes.restore(0, 4)
        lanes.reset(0)
        self.assertEqual(lanes.saved(0, fork=True), ())
        d.lib.ink_lane_fork.assert_called_with(1, 0, 0)

    def test_mixed_single_and_reset(self):
        lanes, d = _fake()
        lanes.prefill(1, [11, 12], 9)
        result = lanes.step({1: (13, 9, 7, True), 0: (1, 4, 0, False)})
        self.assertEqual(result, {1: (14, 13), 0: None})
        self.assertEqual(lanes.step({1: (14, 9, 8, True)}), {1: (15, 14)})
        lanes.reset(1)
        self.assertEqual(lanes.prefix(0), (1,))
        self.assertEqual(lanes.prefix(1), ())
        self.assertEqual(lanes.step({1: (2, 8, 0, True), 0: (3, 4, 5, True)}),
                         {0: (4, 3), 1: (3, 2)})
        self.assertEqual(d.lib.ink_lanes_step.call_count, 3)

    def test_exact_rebind(self):
        lanes, _ = _fake()
        lanes.step({0: (1, 5, 0, True), 1: (2, 6, 0, True)})
        for ids, request in (([], 7), ([1, 2], 7), ([2], 7), ([1], 6), ([1], 5)):
            with self.assertRaises(ValueError):
                lanes.rebind(0, ids, request)
        lanes.rebind(0, [1], 7)
        lanes.step({0: (3, 7, 0, True)})
        self.assertEqual(lanes.prefix(0), (1, 3))

    def test_reject_before_launch(self):
        lanes, d = _fake()
        lanes.step({0: (0, 3, 0, True)})
        for batch in ({}, {True: (0, 5, 0, True)}, {2: (0, 1, 0, False)},
                      {0: (1, 4, 1, True)}, {1: (1, 3, 0, True)},
                      {0: (1, 3, 0, True)}, {0: (1, 3, 1, 1)},
                      {1: (0, -1, 0, True)}, {1: (0, 0, 2**64, True)},
                      {0: (0, 3, 1, True), 1: (VOCAB, 5, 0, True)}):
            with self.assertRaises(ValueError):
                lanes.step(batch)
        with self.assertRaises(ValueError):
            lanes.prefill(0, [1]*8, 3)
        self.assertEqual(d.lib.ink_lanes_step.call_count, 1)
        self.assertEqual(lanes.prefix(0), (0,))
        lanes.reset(0)
        with self.assertRaises(ValueError):
            lanes.step({0: (0, 5, 0, True), 1: (1, 5, 0, True)})

    def test_corrupt_trace_retires_both(self):
        lanes, d = _fake()
        d._verified.side_effect = [3, RuntimeError("bad trace")]
        with self.assertRaises(RuntimeError):
            lanes.step({0: (3, 5, 0, True), 1: (4, 6, 0, True)})
        with self.assertRaises(RuntimeError):
            lanes.reset(0)
        with self.assertRaises(RuntimeError):
            lanes.step({1: (7, 6, 1, True)})
        self.assertEqual(d.lib.ink_lanes_step.call_count, 1)

    @unittest.skipUnless(os.getenv("TREPANNINK_LANES_MODEL"), "opt-in release CUDA lane test")
    def test_serial_equivalence(self):
        # A single loaded checkpoint. Collect serial oracle bytes before
        # permanently switching this decoder into independent lane mode.
        for dtype in ("bfloat16", "float32"):
            with self.subTest(head_dtype=dtype):
                self._compare_lanes(dtype)

    def _compare_lanes(self, dtype):
        with Decoder(os.environ["TREPANNINK_LANES_MODEL"], 64, head_dtype=dtype) as d:
            a, b, c = list(range(40)), list(range(80, 125)), [901, 907, 903, 902]

            def serial(ids, start):
                d.reset()
                return [d.step(t, predict=i >= start)[:2] for i, t in enumerate(ids)]

            aa, bb, cc = serial(a, 35), serial(b, 41), serial(c, 1)
            d.reset()
            lanes = Lanes(d)
            lanes.prefill(0, a[:35], 10)
            lanes.prefill(1, b[:39], 20)

            def check(batch, expected):
                actual = lanes.step(batch)
                self.assertEqual(actual.keys(), expected.keys())
                for slot, oracle in expected.items():
                    if oracle is None:
                        self.assertIsNone(actual[slot])
                    else:
                        token, payload = actual[slot]
                        self.assertEqual(token, oracle[0])
                        # Do not dump 814056-byte private traces on a mismatch.
                        self.assertTrue(payload == oracle[1], f"trace differs for slot {slot}")

            check({1: (b[39], 20, 0, False),
                   0: (a[35], 10, 0, True)},
                  {0: aa[35], 1: None})
            lanes.step({1: (b[40], 20, 0, False)})
            check({1: (b[41], 20, 0, True),
                   0: (a[36], 10, 1, True)},
                  {0: aa[36], 1: bb[41]})
            check({0: (a[37], 10, 2, True)}, {0: aa[37]})
            check({1: (b[42], 20, 1, True)}, {1: bb[42]})
            lanes.reset(0)
            check({0: (c[0], 30, 0, False),
                   1: (b[43], 20, 2, True)},
                  {0: None, 1: bb[43]})
            lanes.rebind(1, b[:44], 40)
            check({0: (c[1], 30, 0, True),
                   1: (b[44], 40, 0, True)},
                  {0: cc[1], 1: bb[44]})
            lanes.reset(1)
            check({0: (c[2], 30, 1, True),
                   1: (c[0], 50, 0, False)},
                  {0: cc[2], 1: None})
            check({0: (c[3], 30, 2, True),
                   1: (c[1], 50, 0, True)},
                  {0: cc[3], 1: cc[1]})
            lanes.reset(0)
            lanes.reset(1)
            check({0: (c[0], 0, 0, False), 1: (c[0], 1, 0, False)}, {0: None, 1: None})
            check({0: (c[1], 0, 0, True), 1: (c[1], 1, 0, True)}, {0: cc[1], 1: cc[1]})
