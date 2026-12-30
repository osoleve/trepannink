"""Host-side invariants for the native runner. No GPU, checkpoint or Torch."""
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from bench.audit_capture import audit, Invalid
from trepannink.__main__ import archive
from trepannink.engine import Record, ROW_BYTES
from trepannink.native import Decoder, ROUTE, route_margins, select, _table, _Lookup
from trepannink.sampling import Settings


class NativeTest(unittest.TestCase):
    def test_history_uses_longest_observed_suffix(self):
        self.assertIsNone(_Lookup([1, 2, 1]).guess())
        history = _Lookup([1, 2, 3, 0, 8, 2, 3, 4, 1, 2, 3])
        self.assertEqual(history.guess(), 0)
        history.push(0)
        self.assertEqual(history.guess(), 8)
        self.assertEqual(_Lookup([1, 2, 3, 1, 2, 4, 1, 2]).guess(), 4)

    def test_lookahead_boundaries(self):
        d = object.__new__(Decoder)
        d._active, d.capacity, d.block_prefill = False, 32, True
        d.reset = lambda: None
        d._prefill = lambda ids: None
        d._step = lambda token, **kw: (7, b"final", None)
        d._verify_pair = lambda token, guess, request, step: [(guess, b"a"), (6, b"b")]
        ids = [3, 4, 5, 3, 4]
        a = list(d.generate(ids, steps=3, lookahead=True))
        self.assertEqual([r.token for r in a], [5, 6, 7])
        self.assertEqual([r.payload for r in a], [b"a", b"b", b"final"])
        self.assertEqual(a[2].prefix_sha256, hashlib.sha256(struct.pack("<7I", *ids, 5, 6)).hexdigest())
        self.assertEqual(list(d.generate(ids, steps=3, lookahead=True, stop_ids=(5,))), a[:1])
        active = d.generate(ids, steps=3, lookahead=True)
        next(active)
        active.close()
        self.assertFalse(d._active)
        self.assertEqual(list(d.generate(ids, steps=3, lookahead=True)), a)
        for opts in (dict(pipeline=True), dict(settings=Settings(.2)),
                     dict(edit=lambda i: None, intervention="x")):
            with self.assertRaises(ValueError):
                next(d.generate(ids, steps=2, lookahead=True, **opts))

    def test_pair_rejection_keeps_only_verified_row(self):
        d = object.__new__(Decoder)
        d._active, d.capacity, d.block_prefill = False, 32, True
        d.reset = lambda: None
        d._prefill = lambda ids: None
        d._step = lambda token, **kw: (token+1, b"final", None)
        d._verify_pair = lambda token, guess, request, step: [(10, b"a")]
        a = list(d.generate([0, 1, 0, 1], steps=2, lookahead=True))
        self.assertEqual([r.token for r in a], [10, 11])

    def test_first_prediction_owns_exact_tail(self):
        from unittest.mock import Mock
        for n in (1, 2, 6, 14, 32, 33, 34, 63, 64, 65, 66):
            d = object.__new__(Decoder)
            d._active, d.capacity, d.block_prefill = False, 80, True
            d.handle = 1
            d.reset = Mock()
            d._prefill = Mock()
            d._step = Mock(return_value=(7, b"scalar", None))
            d._read_queued = Mock(return_value=(9, b"block"))
            d.lib = Mock()
            d.lib.ink_queue_prompt.return_value = d.lib.ink_discard.return_value = 0
            ids = list(range(n))
            row, = d.generate(ids, steps=1, request=83)
            tail = (n-1) % 32 + 1
            d._prefill.assert_called_once_with(ids[:-tail])
            self.assertEqual(row.position, n-1)
            self.assertEqual(row.prefix_sha256, hashlib.sha256(struct.pack(f"<{n}I", *ids)).hexdigest())
            if tail == 1:
                d.lib.ink_queue_prompt.assert_not_called()
                self.assertEqual(row.payload, b"scalar")
            else:
                self.assertEqual(d.lib.ink_queue_prompt.call_args.args[2:], (tail, 83, 0))
                d._read_queued.assert_called_once_with(83, 0)
                d.lib.ink_discard.assert_called_once_with(1)
                self.assertEqual(row.payload, b"block")

    def test_tensor_prefill_validation(self):
        for kw in (dict(prefill_window=512), dict(mma_attention=True),
                   dict(nvfp4_prefill=True), dict(row_major_experts=True),
                   dict(block_prefill=True, prefill_window=128, nvfp4_prefill=1),
                   dict(block_prefill=True, mma_attention=1),
                   *(dict(block_prefill=True, prefill_window=n) for n in (True, 31, 128., 224, 4096))):
            with self.assertRaises(ValueError):
                Decoder("unused", 4096, **kw)

    def test_tensor_tail_and_snapshot(self):
        from unittest.mock import Mock
        for n, incremental, queued in ((8, True, 8), (9, True, 0), (14, False, 14),
                                       (32, True, 0), (33, False, 0), (512, False, 512),
                                       (992, False, 992), (1025, True, 0), (2047, False, 31),
                                       (2048, True, 0), (2048, False, 2048), (2112, False, 64)):
            d = object.__new__(Decoder)
            d._active, d.capacity, d.block_prefill = False, 4096, True
            d.handle, d._prefix = 1, None
            d.prefill_window, d.mma_attention = 2048, True
            d.reset, d._prefill = Mock(), Mock()
            d._step = Mock(return_value=(7, b"scalar", None))
            d._read_queued = Mock(return_value=(9, b"block"))
            d.lib = Mock()
            d.lib.ink_save_prefix.return_value = 0
            d.lib.ink_queue_prompt.return_value = d.lib.ink_discard.return_value = 0
            ids = list(range(n))
            row, = d.generate(ids, steps=1, incremental=incremental)
            d._prefill.assert_called_once_with(ids[:n-(queued or 1)])
            self.assertEqual(row.position, n-1)
            self.assertEqual(d._prefix, tuple(ids[:-1]) if incremental else None)
            if queued:
                self.assertEqual(d.lib.ink_queue_prompt.call_args.args[2:], (queued, 0, int(incremental)))
            else:
                d.lib.ink_queue_prompt.assert_not_called()
                self.assertEqual(row.payload, b"scalar")

    def test_cold_aligned_prefix(self):
        from unittest.mock import Mock
        d = object.__new__(Decoder)
        d._active, d.capacity, d.block_prefill = False, 4096, True
        d.handle, d._prefix = 1, None
        d.prefill_window, d.mma_attention = 2048, True
        d.reset, d._prefill = Mock(), Mock()
        d._read_queued = Mock(return_value=(9, b"block"))
        d.lib = Mock()
        d.lib.ink_queue_aligned.return_value = d.lib.ink_discard.return_value = 0
        for n in (64, 96, 129, 2080):
            with self.assertRaisesRegex(ValueError, "aligned"):
                list(d.generate(range(n), steps=1, save_aligned=True))
        for option in ("reuse", "lookahead", "incremental"):
            with self.assertRaisesRegex(ValueError, "aligned"):
                list(d.generate(range(128), steps=1, save_aligned=True, **{option: True}))
        row, = d.generate(range(2048), steps=1, save_aligned=True)
        self.assertEqual(d.lib.ink_queue_aligned.call_args.args[2:], (2048, 0))
        self.assertEqual((row.position, d.cached_tokens), (2047, 0))
        self.assertEqual(d._prefix, tuple(range(1984)))
        d.lib.ink_queue_prompt.assert_not_called()
        d.lib.ink_save_prefix.assert_not_called()

    def test_route_order_and_corrected_ties(self):
        self.assertEqual(ROUTE.itemsize, 576)
        routes = np.zeros(48, ROUTE)
        routes["weight"] = 1
        routes["id"] = np.arange(8)
        routes["corrected"][0,:8] = .5
        gaps = route_margins(routes)
        self.assertEqual(gaps[0], .5)
        self.assertFalse(gaps[1:].any())
        routes["id"][2,7] = 8
        with self.assertRaises(ValueError):
            route_margins(routes)
        routes["id"][2,7] = 7
        routes["weight"][1,0] = np.inf
        with self.assertRaises(ValueError):
            route_margins(routes)

    def test_route_output_buffer_before_io(self):
        d = object.__new__(Decoder)
        d._active = False
        read_only = np.zeros(48, ROUTE)
        read_only.flags.writeable = False
        for routes in [np.empty(48), np.empty(47, ROUTE), np.empty(96, ROUTE)[::2], read_only]:
            with self.assertRaisesRegex(ValueError, "writable"):
                d.step(0, routes=routes)

    def test_layout_is_more_than_the_tensor_count(self):
        entry = dict(shape=[2], dtype="BF16", data_offsets=[0, 4])
        header = json.dumps({f"model.llm.{i}": entry for i in range(822)}).encode()
        with self.assertRaisesRegex(ValueError, "tensor layout"):
            _table(io.BytesIO(struct.pack("<Q", len(header)) + header))

    def test_select(self):
        values = np.array([0.,3.,3.], np.float32)
        self.assertEqual(select(values,.99,Settings(0)), (1,1))
        self.assertEqual(select(values,.499,Settings(1,.95)), (1,2))
        self.assertEqual(select(values,.5,Settings(1,.95)), (2,2))
        self.assertEqual(select(values,.999,Settings(1,1)), (0,3))
        for u in (1,-1,float("nan")):
            with self.assertRaises(ValueError):
                select(values,u,Settings())
        with self.assertRaises(ValueError):
            select(np.array([np.nan]),.1,Settings())

    def test_queue_policy_before_io(self):
        d = object.__new__(Decoder)
        d._active, d.capacity, d.block_prefill = False, 32, True
        for opts in [dict(settings=Settings()), dict(edit=lambda i: None,intervention="x"),
                     dict(request=-1), dict(seed=True)]:
            with self.assertRaises(ValueError):
                next(d.generate([1,2], steps=1, pipeline=True, **opts))
        with self.assertRaises(ValueError):
            next(d.generate([1,2],steps=32))
        d._active = True
        with self.assertRaises(RuntimeError):
            next(d.generate([1],steps=1))

    def test_receipt_binds_even_finite_state_changes(self):
        data = bytes(ROW_BYTES)
        prefix = hashlib.sha256(struct.pack("<I",42)).hexdigest()
        row = Record(0,0,0,prefix,Settings(0,1),0,0.8444218515250481,0,data,1,"none","cuda")
        source = dict(backend="native", head_dtype="bfloat16", requested_steps=1, checkpoint="1"*64)
        with TemporaryDirectory() as root:
            path, other = Path(root)/"a", Path(root)/"b"
            archive(path,[42],[row],provenance=source)
            self.assertEqual(audit(path,[42])["steps"],1)
            with self.assertRaises(Invalid):
                audit(path,[42],2)
            archive(other,[42],[replace(row,payload=b"x"+data[1:])],provenance=source)
            (path/"00000.npz").write_bytes((other/"00000.npz").read_bytes())
            with self.assertRaisesRegex(Invalid,"hash mismatch"):
                audit(path,[42])
            info = json.loads((other/"complete.json").read_text())
            info["source"]["requested_steps"] = 2
            (other/"complete.json").write_text(json.dumps(info))
            with self.assertRaisesRegex(Invalid,"short capture"):
                audit(other,[42])
