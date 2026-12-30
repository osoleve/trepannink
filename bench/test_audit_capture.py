"""Synthetic decisions only. No model or engine imports."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from bench.audit_capture import audit, Invalid, INK


def digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype='<u4').tobytes()).hexdigest()


class AuditTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.receipt = self.root / 'complete.json'
        self.ids = [12345, 67890]
        self.save(0)
        self.save(1)
        self.finish()

    def finish(self, **changes):
        summary = dict(steps=2, output_sha256=digest([7, 8]),
                       final_prefix_sha256=digest(self.ids + [7, 8]))
        self.receipt.write_text(json.dumps(summary | changes))

    def save(self, i, *, states=None, logits=None, **changes):
        rng = random.Random(77)
        meta = dict(request=0, step=i, position=i+1, seed=77, token=7+i,
                    prefix_sha256=digest(self.ids + [7][:i]), retained=1,
                    uniform=[rng.random() for _ in range(i+1)][-1],
                    settings=dict(temperature=0., top_p=1.), readout='cuda', intervention='none')
        if states is None:
            states = np.zeros((3, 2304), '<u2')
        if logits is None:
            logits = np.zeros(200058, '<f4')
            logits[[7+i, 35]] = 1
        np.savez(self.root / f'{i:05d}.npz', passes_bf16=states, logits=logits,
                 meta=json.dumps(meta | changes))

    def test_ink_axis_maps_greedy_winner_and_checks_sidecar(self):
        ids = np.arange(5, 5+INK["output_rows"], dtype="<u4")
        table = self.root / "output_ids.i32"
        table.write_bytes(ids.tobytes())
        with patch.dict(INK, output_ids_sha256=digest(ids)):
            for i in range(2):
                logits = np.zeros(len(ids), '<f4')
                logits[2+i] = 1
                self.save(i, logits=logits, **INK)
            self.finish(**INK)
            self.assertEqual(audit(self.root, self.ids)["output_rows"], len(ids))
            table.write_bytes(ids[::-1].tobytes())
            with self.assertRaisesRegex(Invalid, "table mismatch"):
                audit(self.root, self.ids)
            table.write_bytes(ids.tobytes())
            self.save(1, logits=logits, token=3, **INK)
            with self.assertRaisesRegex(Invalid, "argmax"):
                audit(self.root, self.ids)
            self.save(1, logits=logits)
            with self.assertRaisesRegex(Invalid, "vocabulary"):
                audit(self.root, self.ids)

    def test_cli(self):
        cmd = [sys.executable, '-B', str(Path(__file__).with_name('audit_capture.py')),
               str(self.root), '--ids', '12345', '67890']
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), dict(steps=2, tied_steps=2))
        self.save(1, settings=dict(temperature=.65, top_p=.95))
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn('unsupported', result.stderr)
        self.assertNotIn('67890', result.stderr)
        self.assertEqual(result.stdout, '')

    def test_attribution_and_sampler(self):
        for change in [dict(request=1), dict(position=1), dict(step=True), dict(seed=-77),
                       dict(readout='eager'), dict(intervention='edit'), dict(retained=True),
                       dict(settings=dict(temperature=0., top_p=.9)), dict(uniform=.5),
                       dict(prefix_sha256=digest(self.ids)), dict(token=35)]:
            with self.subTest(change=change), self.assertRaises(Invalid):
                self.save(1, **change)
                audit(self.root, self.ids)
        self.save(1)
        with self.assertRaisesRegex(Invalid, 'prefix'):
            audit(self.root, self.ids[::-1])
        second = self.root / '00001.npz'
        second.write_bytes((self.root / '00000.npz').read_bytes())
        with self.assertRaisesRegex(Invalid, 'step 1'):
            audit(self.root, self.ids)

    def test_payload(self):
        for states in [np.zeros((2304, 3), '<u2'), np.zeros((3, 2304), '>u2'),
                       np.full((3, 2304), 0xff80, '<u2'), np.full((3, 2304), 0x7fc1, '<u2')]:
            self.save(1, states=states)
            with self.assertRaisesRegex(Invalid, 'BF16|passes_bf16'):
                audit(self.root, self.ids)
        for logits in [np.zeros((1, 200058), '<f4'), np.zeros(200058, '<i4'),
                       np.array([None], object), np.zeros(200058, '<f4')]:
            if logits.dtype == '<f4' and logits.ndim == 1:
                logits[-1] = np.nan
            self.save(1, logits=logits)
            with self.assertRaisesRegex(Invalid, 'logits'):
                audit(self.root, self.ids)
        self.save(1, token=35)
        self.finish(output_sha256=digest([7, 35]), final_prefix_sha256=digest(self.ids+[7, 35]))
        with self.assertRaisesRegex(Invalid, 'argmax'):
            audit(self.root, self.ids)

    def test_inventory_and_receipts(self):
        for change in [dict(steps=3), dict(steps=2.), dict(output_sha256='0'*64),
                       dict(final_prefix_sha256='0'*64)]:
            self.finish(**change)
            with self.assertRaises(Invalid):
                audit(self.root, self.ids)
        self.finish()
        row = self.root / '00001.npz'
        for extra in ['00002.partial', '00002.npz']:
            (self.root / extra).touch()
            with self.assertRaises(Invalid):
                audit(self.root, self.ids)
            (self.root / extra).unlink()
        row.write_bytes(row.read_bytes()[:-12])
        with self.assertRaisesRegex(Invalid, 'unreadable'):
            audit(self.root, self.ids)
        row.unlink()
        with self.assertRaises(Invalid):
            audit(self.root, self.ids)
        self.receipt.unlink()
        with self.assertRaisesRegex(Invalid, 'receipt'):
            audit(self.root, self.ids)

    def test_requested_limit_and_stop(self):
        with self.assertRaisesRegex(Invalid, 'short'):
            audit(self.root, self.ids, steps=3)
        logits = np.zeros(200058, '<f4')
        logits[199999] = 1
        self.save(1, token=199999, logits=logits)
        self.finish(output_sha256=digest([7, 199999]),
                    final_prefix_sha256=digest(self.ids+[7, 199999]))
        self.assertEqual(audit(self.root, self.ids, steps=3)['steps'], 2)
        self.save(0, token=199999, logits=logits)
        with self.assertRaisesRegex(Invalid, 'after stop'):
            audit(self.root, self.ids)
