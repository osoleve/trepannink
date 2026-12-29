"""CPU Inkling 2 vision tower. Only NumPy and (for inline media) Pillow.

Each 40x40 grid cell becomes one post-normalization decoder embedding.
The checkpoint is memory mapped. One image is evaluated at a time so the
attention matrix remains local to that image and the request can be bounded.
"""
import base64
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np


@dataclass
class ImageGrid:
    pixels: np.ndarray  # padded HWC, raw 0..255 with -1 for missing pixels

    @property
    def count(self):
        return (self.pixels.shape[0] // 40) * (self.pixels.shape[1] // 40)


def _read_image(url, remaining):
    from PIL import Image

    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str):
        raise ValueError("expected an inline image data URL")
    header, _, payload = url.partition(",")
    types = {"data:image/png;base64": "PNG", "data:image/jpeg;base64": "JPEG",
             "data:image/webp;base64": "WEBP"}
    fmt = types.get(header.lower())
    if not fmt or not payload:
        raise ValueError("use inline base64 PNG, JPEG or WebP images")
    try:
        raw = base64.b64decode(payload, validate=True)
        with Image.open(BytesIO(raw), formats=[fmt]) as im:
            w, h = im.size
            rows, cols = (h + 39) // 40, (w + 39) // 40
            if rows * cols > remaining:
                raise ValueError("image token budget exceeded")
            if getattr(im, "is_animated", False):
                raise ValueError("only still images are supported")
            pixels = np.full((rows * 40, cols * 40, 3), -1, np.int16)
            if "A" in im.getbands() or "transparency" in im.info:
                # Release alpha background is an 8-pixel gray checkerboard.
                y, x = np.ogrid[:h, :w]
                bg = (204 - 51 * ((x // 8 + y // 8) % 2)).astype(np.uint8)
                background = Image.fromarray(bg).convert("RGB")
                rgba = im.convert("RGBA")
                background.paste(rgba, mask=rgba.getchannel("A"))
                im = background
            pixels[:h, :w] = np.asarray(im.convert("RGB"))
            return ImageGrid(pixels)
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("invalid inline image") from exc


def prepare_images(messages, max_tokens=256) -> list[ImageGrid]:
    """Decode only local inline data in message order, before constructing IDs."""
    images = []
    if not isinstance(messages, list):
        raise ValueError("expected a list of messages")
    for msg in messages:
        parts = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(parts, list):
            continue
        for part in parts:
            if not isinstance(part, dict) or part.get("type") not in ("image_url", "image", "input_image"):
                continue
            if msg.get("role") not in ("user", "tool"):
                raise ValueError("image requires a user or tool message")
            grid = _read_image(part.get("image_url", part.get("image")), max_tokens)
            images.append(grid)
            max_tokens -= grid.count
    return images


def _bf(x):
    """BF16 round to nearest even, stored in float32 for CPU arithmetic."""
    bits = x.view(np.uint32)
    return ((bits + 32767 + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def _patches(pixels):
    # Mirror the release's intermediate BF16 CLIP representation.
    mean = np.array([.48145466, .4578275, .40821073], np.float32)
    std = np.array([.26862954, .26130258, .27577711], np.float32)
    clip = _bf((pixels.astype(np.float32) / 255 - mean) /
               np.array([.26862954, .2613026, .2757771], np.float32))
    rgb = _bf((clip * std + mean) * 2 - 1)
    h, w = pixels.shape[:2]
    return rgb.reshape(h//20, 20, w//20, 20, 3).swapaxes(1, 2).reshape(-1, 1200)


def _positions(table, h, w):
    """Resample the 32x32 learned position grid at patch centers."""
    def resize(src, count, axis):
        t = (np.arange(count, dtype=np.float32) + .5) * 32 / count - .5
        t = np.clip(t, 0, 31)
        i = t.astype(np.int32)
        frac = (t - i.astype(np.float32)).reshape((-1, 1, 1) if axis == 0 else (1, -1, 1))
        return (src.take(i, axis=axis) * (1 - frac)
                + src.take(np.minimum(i+1, 31), axis=axis) * frac)
    table = table.reshape(32, 32, -1)
    # Bound scratch for wide panoramas whose target height is below 32.
    if h < 32 < w:
        table = resize(resize(table, h, 0), w, 1)
    else:
        table = resize(resize(table, w, 1), h, 0)
    return _bf(table.reshape(h*w, -1))


def _angles(h, w):
    y, x = np.indices((h, w)).reshape(2, -1) + 1
    xy = np.column_stack((x, y)).astype(np.float32)
    xy = np.pad(xy, ((1, 0), (0, 0)))  # CLS has zero phase
    freq = (10000. ** (-np.arange(16) / 16)).astype(np.float32)
    phase = (xy[:, :, None] * freq).reshape(-1, 1, 32)
    return np.cos(phase), np.sin(phase)


def _rotate(x, cos, sin):
    even = x[..., ::2]
    odd = x[..., 1::2]
    pairs = np.stack((even*cos - odd*sin, even*sin + odd*cos), axis=-1)
    return _bf(pairs.reshape(x.shape))


def _attention(q, k, v, angles):
    q, k = (_rotate(t.reshape(-1, 16, 64), *angles).swapaxes(0, 1) for t in (q, k))
    v = v.reshape(-1, 16, 64).swapaxes(0, 1)
    out = np.empty_like(v)
    # Tile queries only. Every key participates, including the class token.
    for start in range(0, q.shape[1], 128):
        rows = slice(start, start + 128)
        score = q[:, rows] @ k.swapaxes(1, 2)
        score -= score.max(axis=-1, keepdims=True)
        np.exp(score * .125, out=score)
        score /= score.sum(axis=-1, keepdims=True)
        out[:, rows] = score @ v
    return _bf(out.swapaxes(0, 1).reshape(-1, 1024))


def _gelu(x):
    # Normal CDF via Abramowitz & Stegun 26.2.17, avoiding a SciPy dependency.
    t = 1 / (1 + .2316419 * np.abs(x))
    p = ((((1.330274429*t - 1.821255978)*t + 1.781477937)*t - .356563782)*t + .319381530)*t
    tail = .3989422804 * np.exp(-.5*x*x) * p
    return _bf(x * np.where(x < 0, tail, 1 - tail))


class VisionEncoder:
    """Use the release's BF16 model.visual tensors from the native model dir."""

    def __init__(self, model_dir):
        path = Path(model_dir) / "model-00001-of-00001.safetensors"
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= 8 << 20:
                raise ValueError("invalid model header")
            header = json.loads(f.read(size))
        visual = {k: v for k, v in header.items() if k.startswith("model.visual.")}
        digest = hashlib.sha256(json.dumps(visual, sort_keys=True).encode()).hexdigest()
        if digest != "0ce51be0f59483bdec7b5452355f95619a12b2f727ccce779b07d6edcc955331":
            raise ValueError("unexpected vision tensor layout")
        data = np.memmap(path, dtype="<u2", mode="r", offset=8 + size)
        self.weights = {}
        for key, info in visual.items():
            lo, hi = info["data_offsets"]
            value = data[lo//2:hi//2].reshape(info["shape"])
            self.weights[key.removeprefix("model.visual.")] = value

    def _w(self, name):
        return (self.weights[name].astype(np.uint32) << 16).view(np.float32)

    def _linear(self, x, name):
        out = x @ self._w(name + ".weight").T
        if name + ".bias" in self.weights:
            out += self._w(name + ".bias")
        return _bf(out)

    def _norm(self, x, name):
        center = x - x.mean(axis=-1, keepdims=True)
        norm = center / np.sqrt((center * center).mean(axis=-1, keepdims=True) + 1e-5)
        return _bf(norm * self._w(name + ".weight") + self._w(name + ".bias"))

    def _encode_one(self, image, cancelled):
        h, w = (n // 20 for n in image.pixels.shape[:2])
        emb = "backbone.embeddings."
        patches = self._linear(_patches(image.pixels), emb + "patch_embedding")
        patches += _positions(self._w(emb + "position_embedding"), h, w)
        cls = self._w(emb + "class_embedding") + self._w(emb + "cls_position_embedding")
        x = self._norm(_bf(np.vstack((cls, patches))), "backbone.ln_pre")
        angles = _angles(h, w)
        for i in range(23):
            if cancelled is not None and cancelled():
                raise ConnectionAbortedError()
            layer = f"backbone.layers.{i}."
            attention = layer + "self_attn."
            a = self._norm(x, layer + "ln_1")
            q, k, v = (self._linear(a, attention + p + "_proj") for p in "qkv")
            update = self._linear(_attention(q, k, v, angles), attention + "out_proj")
            x = _bf(x + _bf(update * self._w(layer + "ls_1.gamma")))
            a = self._norm(x, layer + "ln_2")
            inner = _gelu(self._linear(a, layer + "mlp.c_fc"))
            update = self._linear(inner, layer + "mlp.c_proj")
            x = _bf(x + _bf(update * self._w(layer + "ls_2.gamma")))
        # Group neighboring 2x2 patches, in raster order within each cell.
        cells = x[1:].reshape(h//2, 2, w//2, 2, 1024).swapaxes(1, 2).reshape(-1, 4096)
        return self._linear(_gelu(self._linear(cells, "proj_in")), "proj_out")

    def encode(self, images, *, cancelled=None) -> np.ndarray:
        """C-contiguous BF16 bits, one row per image placeholder in prompt order."""
        result = np.empty((sum(im.count for im in images), 2304), np.uint16)
        start = 0
        for image in images:
            if cancelled is not None and cancelled():
                raise ConnectionAbortedError()
            rows = self._encode_one(image, cancelled)
            if not np.isfinite(rows).all():
                raise ValueError("non-finite vision embedding")
            result[start:start + image.count] = rows.view(np.uint32) >> 16
            start += image.count
        return result
