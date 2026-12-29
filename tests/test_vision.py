"""CPU-only vision tests. No model or network connection required."""
import base64
from io import BytesIO
import math
import unittest

import numpy as np
from PIL import Image

from trepannink.chat import encode_chat
from trepannink.vision import (
    ImageGrid, VisionEncoder, _angles, _attention, _bf, _gelu,
    _patches, _positions, prepare_images,
)


def _part(im):
    data = BytesIO()
    im.save(data, "PNG")
    url = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


class _Tokenizer:
    def encode(self, text, add_special_tokens):
        self.ids = list(text.encode())
        return self


class ImageTest(unittest.TestCase):
    def test_padding_alpha_and_prompt(self):
        transparent = _part(Image.new("RGBA", (41, 13), (0, 0, 255, 0)))
        red = _part(Image.new("RGB", (40, 40), "red"))
        msgs = [{"role": "user", "content": [transparent, "test", red]}]
        a, b = prepare_images(msgs, max_tokens=3)
        self.assertEqual(a.pixels.shape, (40, 80, 3))
        self.assertTrue((a.pixels[:8, :8] == 204).all())
        self.assertTrue((a.pixels[8:13, :8] == 153).all())
        self.assertTrue((a.pixels[13:] == -1).all())
        self.assertTrue((a.pixels[:, 41:] == -1).all())
        self.assertTrue((b.pixels == [255, 0, 0]).all())
        ids = encode_chat(_Tokenizer(), msgs, image_counts=[a.count, b.count])
        expected = [200000, 200005, 200054, 200054, 200010,
                    200000, 200004, *b"test", 200010,
                    200000, 200005, 200054, 200010]
        self.assertEqual(ids[-len(expected):], expected)
        with self.assertRaises(ValueError):
            prepare_images(msgs, max_tokens=2)
        for counts in ([2], [2, 1, 1], [0, 1]):
            with self.assertRaises(ValueError):
                encode_chat(_Tokenizer(), msgs, image_counts=counts)

    def test_no_fetch(self):
        for url in ("file:///path", "https://example.org/image", "data:image/png;base64,?",
                    "data:image/png;base64,YWJj"):
            with self.assertRaises(ValueError):
                prepare_images([{"role": "user", "content": [{"type": "image_url", "image_url": url}]}])
        self.assertFalse(prepare_images([{"role": "user", "content": "hello"}]))

    def test_raster_order(self):
        pixels = np.zeros((40, 80, 3), np.int16)
        pixels[20:, 40:, 1] = 255
        patches = _patches(pixels)
        self.assertEqual(patches.shape, (8, 1200))
        np.testing.assert_array_equal(np.flatnonzero(patches[:, 1] > 0), [6, 7])
        table = np.arange(1024, dtype=np.float32).reshape(1024, 1)
        np.testing.assert_array_equal(_positions(table, 32, 32), _bf(table))

    def test_attention_is_bidirectional_and_tiled(self):
        zeros = np.zeros((129, 1024), np.float32)
        v = zeros.copy()
        v[-1] = 129
        cos, sin = _angles(8, 16)
        np.testing.assert_array_equal(cos[0], np.ones((1, 32)))
        np.testing.assert_allclose(sin[2, 0, [0, 16]], np.sin([2., 1.]))
        np.testing.assert_array_equal(_attention(zeros, zeros, v, (cos, sin)), 1)

    def test_bf16_and_gelu(self):
        midpoint = np.array([1 + 1/256, 1 + 3/256], np.float32)
        np.testing.assert_array_equal(_bf(midpoint), [1, 1 + 1/64])
        x = np.linspace(-6, 6, 501, dtype=np.float32)
        expected = np.array([v * math.erfc(-v / math.sqrt(2)) / 2 for v in x])
        np.testing.assert_allclose(_gelu(x), expected, rtol=.004, atol=1e-6)

    def test_multiple_embedding_grids(self):
        encoder = VisionEncoder.__new__(VisionEncoder)
        encoder._encode_one = lambda im, cancelled: np.full((im.count, 2304), im.count, np.float32)
        with self.assertRaises(ConnectionAbortedError):
            encoder.encode([ImageGrid(np.empty((40, 40, 3)))], cancelled=lambda: True)
        result = encoder.encode([ImageGrid(np.empty((40, w, 3))) for w in (80, 40)])
        self.assertEqual(result.shape, (3, 2304))
        self.assertTrue(result.flags.c_contiguous)
        self.assertEqual(result.dtype, np.uint16)
        np.testing.assert_array_equal(result[:, 0], [0x4000, 0x4000, 0x3f80])
