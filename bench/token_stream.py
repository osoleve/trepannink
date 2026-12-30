"""Loopback-only fixed-length ID streaming fixture. No tool execution."""
from contextlib import closing
import hashlib
from http.server import BaseHTTPRequestHandler
import json
import struct
import time
import uuid

from trepannink.engine import row_bytes
from trepannink.observe import observe
from trepannink.sampling import Settings


def packed(ids):
    return struct.pack(f"<{len(ids)}I", *ids)


def digest(ids):
    return hashlib.sha256(packed(ids)).hexdigest()


def request_body(ids, count, salt):
    return dict(model="inkling-2-mini", prompt=ids, max_tokens=count, temperature=0,
                seed=77, stream=True, return_token_ids=True, add_special_tokens=False,
                ignore_eos=True, cache_salt=salt, stream_options=dict(include_usage=True))


class Reader:
    """Record and reduce every payload before acknowledging the request."""

    def __init__(self, folder, request, ids, *, settings=Settings(0, 1), seed=77, direct=False,
                 output_map=None):
        self.output_map = output_map
        self.direct = direct
        self.settings, self.seed = settings, seed
        self.prefix = hashlib.sha256(packed(ids))
        self.trace = hashlib.sha256()
        self.request = request
        self.start = len(ids)-1
        self.count = 0
        self.path = folder / f"{request:04d}"

    def __enter__(self):
        path = self.path.with_suffix(".bin")
        if self.direct:
            from bench.direct_trace import DirectTrace
            self.binary = DirectTrace(path)
        else:
            self.binary = path.open("xb")
        try:
            self.frames = self.path.with_suffix(".jsonl").open("x", encoding="utf-8")
        except BaseException:
            self.binary.close()
            raise
        return self

    def __exit__(self, *exc):
        try:
            self.frames.close()
        finally:
            self.binary.close()

    def add(self, row):
        if (row.request != self.request or row.step != self.count or row.position != self.start+self.count
                or row.prefix_sha256 != self.prefix.hexdigest() or row.settings != self.settings
                or row.seed != self.seed or row.intervention != "none" or row.readout != "cuda"
                or row.retained < 1 or row.output_map is not self.output_map
                or len(row.payload) != row_bytes(self.output_map)):
            raise ValueError("bad trace metadata")
        frame = observe(row)
        if not self.settings.temperature and (frame["top2_ids"][0] != row.token
                                              or frame["chosen_rank"] != 1 or row.retained != 1):
            raise ValueError("invalid greedy trace")
        frame.update(head_dtype="float32", seed=row.seed, temperature=self.settings.temperature,
                     top_p=self.settings.top_p,
                     intervention=row.intervention, readout=row.readout)
        if self.settings.temperature:
            frame.update(uniform=row.uniform, retained=row.retained)
        self.frames.write(json.dumps(frame, allow_nan=False) + "\n")
        token = packed([row.token])
        for block in (row.payload, token):
            self.trace.update(block)
            if self.binary.write(block) != len(block):
                raise IOError("short capture")
        self.prefix.update(token)
        self.count += 1


def handler(decoder, tok, folder):
    """Single owner, one block-aligned snapshot, exact prefix plus salt."""
    if decoder.head_dtype != "float32":
        raise ValueError("FP32 projection required")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"
        serial = 0
        saved = None

        def log_message(self, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            if self.path != "/v1/completions" or not 0 < n <= 16384:
                self.send_error(400)
                return
            body = json.loads(self.rfile.read(n))
            ids, count, salt = (body[k] for k in ("prompt", "max_tokens", "cache_salt"))
            if (body != request_body(ids, count, salt) or not isinstance(ids, list)
                    or not ids or type(count) is not int or not 1 <= count <= 128
                    or len(ids)+count-1 > decoder.capacity or not isinstance(salt, str)
                    or not salt or any(type(v) is not int or not 0 <= v < 200058 for v in ids)):
                self.send_error(400)
                return
            Handler.serial += 1
            req = Handler.serial
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            base = dict(id="cmpl-"+uuid.uuid4().hex, model=body["model"],
                        object="text_completion", created=int(time.time()))

            def emit(choices, **extra):
                data = json.dumps(dict(**base, choices=choices, **extra), separators=(",", ":"))
                self.wfile.write(b"data: " + data.encode() + b"\n\n")

            length = (len(ids)-1)//64*64
            key = (salt, ids[:length])
            hit = bool(length and Handler.saved == key)
            inline = False
            if length and not hit:
                Handler.saved = None
                inline = hasattr(decoder, "can_save_aligned") and decoder.can_save_aligned(len(ids))
                if not inline:
                    decoder.save_prefix(ids[:length])
                    Handler.saved = key
            rows = decoder.generate(ids, steps=count, request=req, seed=77, pipeline=True,
                                    stop_ids=(), reuse=bool(length) and not inline,
                                    **({"save_aligned": True} if inline else {}))
            with Reader(folder, req, ids) as reader, closing(rows):
                for row in rows:
                    if decoder.cached_tokens != (0 if inline else length):
                        raise ValueError("unexpected restored prefix")
                    if inline and not row.step:
                        Handler.saved = key
                    reader.add(row)
                    emit([dict(index=0, prompt_token_ids=None if row.step else ids,
                               token_ids=[row.token], text=tok.decode([row.token]), logprobs=None,
                               finish_reason="length" if reader.count == count else None)])
            if reader.count != count:
                raise ValueError("incomplete trace")
            # The last ID was sent before final synchronization and close.
            emit([], usage=dict(prompt_tokens=len(ids), completion_tokens=count,
                                total_tokens=len(ids)+count),
                 receipt=dict(request=req, cached=length if hit else 0, records=reader.count,
                              sha256=reader.trace.hexdigest(), bytes=reader.path.with_suffix(".bin").stat().st_size))
            self.wfile.write(b"data: [DONE]\n\n")

    return Handler
