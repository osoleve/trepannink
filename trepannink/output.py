"""Optional output-row selection for the pinned Inkling 2 Mini tokenizer.

Native input, feedback and trace token IDs always use the original namespace.
Only the last axis of a score tensor uses compact indices.
"""
import hashlib
import json

from .loop import _TOKENIZER

NAME = "INK-8859-1"
ROWS = 104530
SHA256 = "c7b2e480f7b471ca35d1787da208fef55041060da36ff0f55de6c10e5773105f"
SIDECAR = "output_ids.i32"


def metadata():
    return dict(output_vocabulary=NAME, output_rows=ROWS, output_ids_sha256=SHA256)


def _keep(raw):
    if len(raw) == 1 or raw.isascii():
        return True
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return all(n <= 0x7f or 0xa0 <= n <= 0xbf or 0x2000 <= n <= 0x23ff for n in map(ord, text))


class Ink88591:
    """Immutable little-endian int32 row map, validated on construction."""
    def __init__(self, raw):
        import numpy as np
        raw = bytes(raw)
        if len(raw) != 4*ROWS or hashlib.sha256(raw).hexdigest() != SHA256:
            raise ValueError("unexpected INK-8859-1 output map")
        self.ids = np.frombuffer(raw, "<u4")
        inverse = np.full(200058, -1, dtype=np.int32)
        inverse[self.ids] = np.arange(ROWS)
        self._index = np.frombuffer(inverse.tobytes(), "<i4")

    @classmethod
    def from_tokenizer(cls, path):
        import numpy as np
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != _TOKENIZER:
            raise ValueError("INK-8859-1 requires the pinned tokenizer")
        spec = json.loads(raw)
        # Reconstruct the reversible ByteLevel alphabet, including space
        # prefixes. Decoding each token with replacement loses fragments.
        direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
        decode = {chr(i): i for i in direct}
        decode.update({chr(256+j): i for j, i in enumerate(sorted(set(range(256))-direct))})
        keep = {t["id"] for t in spec["added_tokens"]}
        for chars, token in spec["model"]["vocab"].items():
            if _keep(bytes(decode[c] for c in chars)):
                keep.add(token)
        return cls(np.asarray(sorted(keep), dtype="<u4").tobytes())

    def token(self, index):
        if not 0 <= index < ROWS:
            raise ValueError("invalid compact score index")
        return int(self.ids[index])

    def index(self, token):
        if not 0 <= token < len(self._index) or self._index[token] < 0:
            raise ValueError("token has no INK-8859-1 output score")
        return int(self._index[token])

    def write(self, folder):
        with (folder / SIDECAR).open("xb") as f:
            f.write(self.ids.tobytes())
