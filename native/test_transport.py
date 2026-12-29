"""Standalone CUDA smoke test. Run from native/ after make. No tensor framework."""

import ctypes as C
from pathlib import Path
import struct
import time
import unittest

if __package__:
    from .transport import Ring, STATE1, LOGITS
else:
    from transport import Ring, STATE1, LOGITS


def checked(rc):
    if rc:
        raise RuntimeError(f"CUDA runtime error {rc}")


@unittest.skipUnless(Path(__file__).with_name("libinktrace.so").is_file(),
                     "build native/libinktrace.so on a Spark first")
class TransportTest(unittest.TestCase):
    def test_cuda_round_trip(self):
        rt = C.CDLL("libcudart.so")
        device, stream = C.c_void_p(), C.c_void_p()
        state = struct.pack("<H", 0x3F80) * 2304
        scores = struct.pack("<5f", 0, -1, 5, -3, 1)
        raw = state + scores + struct.pack("<I", 2)
        checked(rt.cudaMalloc(C.byref(device), C.c_size_t(len(raw))))
        self.addCleanup(lambda: checked(rt.cudaFree(device)))
        checked(rt.cudaStreamCreateWithFlags(C.byref(stream), 1))
        self.addCleanup(lambda: checked(rt.cudaStreamDestroy(stream)))

        # Asynchronous copy and capture share a non-default stream.
        checked(rt.cudaMemcpyAsync(device, raw, C.c_size_t(len(raw)), 1, stream))
        r = Ring(slots=1, max_vocab=5)
        self.addCleanup(r.close)
        p = device.value
        args = (2**63 + 4, 2**33, STATE1 | LOGITS, 5, None, p, None,
                p + len(state), p + len(state) + len(scores), stream.value)
        with self.assertRaises(ValueError):
            r.submit(-1, *args[1:])
        self.assertTrue(r.submit(*args))
        self.assertFalse(r.submit(*args))
        with self.assertRaises(RuntimeError):
            r.close()
        deadline = time.monotonic() + 5
        view = r.peek()
        while view is None:
            self.assertLess(time.monotonic(), deadline, "event failed to complete")
            view = r.peek()
        self.assertEqual((view.request_id, view.step, view.mask, view.vocab), args[:4])
        self.assertEqual((view.sequence, view.sampled_id), (0, 2))
        self.assertEqual(view.bytes, len(raw) - 4)
        self.assertEqual(C.string_at(view.payload, view.bytes), state + scores)
        r.release(view.sequence)
        self.assertIsNone(r.peek())
        r.close()


if __name__ == "__main__":
    unittest.main()
