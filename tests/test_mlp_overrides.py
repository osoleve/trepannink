"""Test surgical expert-output substitutions and restoration of the control."""
import ctypes as C
import os
import unittest
from unittest.mock import Mock

import numpy as np

from trepannink.native import Decoder, ROUTE, WIDTH


class OverrideTests(unittest.TestCase):
    def setUp(self):
        d = self.d = object.__new__(Decoder)
        d.handle = 1
        d._active = False
        d.lib = Mock()
        self.zero = np.zeros(WIDTH, np.uint16)

    def test_invalid_settings_before_open(self):
        with self.assertRaisesRegex(ValueError, "retired"):
            Decoder("unused", 1, mapped_weights=True)
        with self.assertRaisesRegex(ValueError, "head"):
            Decoder("unused", 1, head_dtype="fp16")

    def test_reject_bad_overrides_before_launch(self):
        z = self.zero
        for patches in ({}, [], {-1: z}, {48: z}, {True: z}, {1: z[:-1]}, {1: z.tolist()},
                        {1: z.view(np.int16)}, {1: z + 0x7f80}, {1: z + 0xff81}):
            with self.assertRaisesRegex(ValueError, "MLP"):
                self.d.step(11, mlp_overrides=patches)
        for args in (dict(reference=np.zeros((338, WIDTH), np.uint16)),
                     dict(edit=(1, np.zeros(WIDTH)))):
            with self.assertRaisesRegex(ValueError, "MLP"):
                self.d.step(11, mlp_overrides={0: z}, **args)
        self.assertFalse(self.d.lib.mock_calls)

    def test_first_and_last_and_no_leak(self):
        start, end = self.zero + 0x3f80, self.zero + 0x4000

        def accept(handle, token, request, step, record, chosen, debug, routes, data, mask):
            self.assertEqual(mask, (1 << 47) | 1)
            buf = np.ctypeslib.as_array((C.c_uint16 * (48 * WIDTH)).from_address(data))
            rows = buf.reshape(48, WIDTH)
            self.assertTrue(np.array_equal(rows[0], start))
            self.assertTrue(np.array_equal(rows[-1], end))
            self.assertFalse(rows[1:-1].any())
            return 0

        self.d.lib.ink_step_patched.side_effect = accept
        self.d.lib.ink_step_routes.return_value = 0
        self.d.step(11, predict=False, mlp_overrides={47: end, 0: start[::-1]})
        self.d.step(22, predict=False)
        self.d.lib.ink_step_patched.assert_called_once()
        self.d.lib.ink_step_routes.assert_called_once()

    @unittest.skipUnless(os.getenv("TREPANNINK_NUMERIC_MODEL"), "opt-in release CUDA replay")
    def test_prefix_identity_patch_and_restore(self):
        with Decoder(os.environ["TREPANNINK_NUMERIC_MODEL"], 16, head_dtype="float32") as d:
            d.save_prefix([11, 22])

            def run(patches):
                d.reset()
                for token in (11, 22):
                    d.step(token, predict=False)
                r = np.empty(48, ROUTE)
                token, payload, states = d.step(33, debug=True, routes=r, mlp_overrides=patches)
                following = d.step(11)[:2]
                return token, payload, states, r, following

            def same(a, b):
                self.assertTrue(a[:2] == b[:2] and a[4] == b[4])
                self.assertTrue(np.array_equal(a[2], b[2]))
                self.assertTrue(np.array_equal(a[3], b[3]))

            control = run(None)
            same(control, run({i: control[2][7*i+6] for i in range(48)}))
            changed = run({15: self.zero})
            self.assertTrue(np.array_equal(control[2][:111], changed[2][:111]))
            self.assertTrue(np.array_equal(control[3][:16], changed[3][:16]))
            self.assertFalse(changed[2][111].any())
            self.assertTrue(control[1] != changed[1])
            same(control, run(None))
            for mode in ({}, dict(pipeline=True), dict(lookahead=True)):
                rows = list(d.generate([11, 22, 33], steps=3, stop_ids=(), reuse=True, **mode))
                self.assertTrue((rows[0].token, rows[0].payload) == control[:2])
                if not mode:
                    oracle = rows
                else:
                    self.assertTrue(rows == oracle)
