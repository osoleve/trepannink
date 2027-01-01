"""Loopback-only OpenAI chat interface for the release checkpoint.

One owner of the decoder at a time. The service returns requests for tools
as data. No tool implementation, remote media fetcher or agent lives here.
"""
import argparse
from contextlib import closing, ExitStack, nullcontext
from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import secrets
import select
import socket
import threading
import time
from urllib.parse import urlsplit

from .chat import ChatDecoder, STOP_IDS, _declaration, encode_chat
from .loop import _digest
from .native import Decoder, Settings

MODEL = "inkling-2-mini"
RELEASE = "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"
MAX_BODY = 12 << 20


def _number(obj, key, default):
    value = obj.get(key)
    if value is None:
        return default
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(key)
    return value


@dataclass
class Plan:
    ids: list
    limit: int
    settings: Settings
    seed: int
    stream: bool
    usage: bool
    tools: frozenset[str]
    parallel: bool
    images: list


def plan(body, tokenizer, capacity, *, vision=False):
    if not isinstance(body, dict) or body.get("model") != MODEL:
        raise ValueError("model")
    for key, default in (("n", 1), ("frequency_penalty", 0), ("presence_penalty", 0),
                         ("repetition_penalty", 1)):
        if _number(body, key, default) != default:
            raise ValueError(key)
    supported = {"model", "messages", "stream", "stream_options", "temperature", "top_p",
                 "max_tokens", "max_completion_tokens", "seed", "tools", "tool_choice",
                 "reasoning_effort", "parallel_tool_calls", "user", "n", "presence_penalty",
                 "frequency_penalty", "repetition_penalty", "metadata", "store"}
    if any(k not in supported and v is not None and v is not False and v != []
           for k, v in body.items()) or body.get("store"):
        raise ValueError("unsupported option")
    stream = body.get("stream", False)
    opts = body.get("stream_options")
    if opts is None:
        opts = {}
    if (type(stream) is not bool or not isinstance(opts, dict) or
            set(opts) - {"include_usage"} or type(opts.get("include_usage", False)) is not bool):
        raise ValueError("stream options")
    seed = body.get("seed")
    if seed is None:
        seed = secrets.randbits(63)
    if type(seed) is not int or not -(2**63) <= seed < 2**63:
        raise ValueError("seed")
    settings = Settings(_number(body, "temperature", 1.), _number(body, "top_p", 1.))
    messages, tools = body.get("messages"), body.get("tools")
    choice = body.get("tool_choice")
    images = []
    additional = {}
    if vision:
        from .vision import prepare_images
        images = prepare_images(messages, max_tokens=min(capacity, 256))
        additional["image_counts"] = [img.count for img in images]
    parallel = body.get("parallel_tool_calls", True)
    ids = encode_chat(tokenizer, messages, tools, body.get("reasoning_effort"), choice,
                      parallel, **additional)
    declared, _ = _declaration(tools, choice, parallel)
    limits = [body[k] for k in ("max_completion_tokens", "max_tokens") if body.get(k) is not None]
    limit = limits[0] if limits else min(16000, capacity - len(ids))
    if len(limits) > 1 or type(limit) is not int or limit < 1 or len(ids)+limit > capacity:
        raise ValueError("invalid length")
    return Plan(ids, limit, settings, seed, stream, bool(opts.get("include_usage")),
                frozenset(spec["name"] for spec in declared), parallel, images)


def _json(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf8")


class Chat:
    def __init__(self, decoder, tokenizer, sampler=None, observer=None, vision=None, lanes=1):
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.sampler = sampler
        self.observer = observer
        self.vision = vision
        self.owner = threading.Lock()
        # Let the next round of requests wait behind a full set of lanes.
        self.admission = threading.BoundedSemaphore(max(4, 2*lanes))
        self.last = None

    def complete(self, req, cancelled):
        """Consume each verified decision once, including termination markers."""
        request = secrets.randbits(63)
        common = dict(id=f"chatcmpl-{request:016x}", model=MODEL, created=int(time.time()))
        def chunk(delta, finish_reason=None):
            return dict(common, object="chat.completion.chunk",
                        choices=[dict(index=0, delta=delta, finish_reason=finish_reason)])
        parser = ChatDecoder(self.tokenizer, tool_names=req.tools, parallel=req.parallel)
        if req.stream:
            yield chunk({"role": "assistant"})
        images = self.vision.encode(req.images, cancelled=cancelled) if req.images else None
        trace = hashlib.sha256()
        count = 0
        stop = False
        rows = self.decoder.generate(
            req.ids, steps=req.limit, settings=req.settings, seed=req.seed, request=request,
            sampler=self.sampler, incremental=True, pipeline=not req.settings.temperature,
            cancelled=cancelled, image_embeddings=images)
        with closing(rows):
            for row in rows:
                if cancelled():
                    raise ConnectionAbortedError()
                if (stop or count >= req.limit or row.request != request or row.step != count
                        or row.position != len(req.ids)+count-1):
                    raise RuntimeError("out-of-order trace")
                trace.update(row.payload)
                trace.update(row.token.to_bytes(4, "little"))
                if self.observer:
                    self.observer(row)
                count += 1
                stop = row.token in STOP_IDS
                for delta in parser.feed(row.token):
                    if req.stream:
                        yield chunk(delta)
        if not stop and count != req.limit:
            raise RuntimeError("incomplete generation")
        for delta in parser.finish():
            if req.stream:
                yield chunk(delta)
        reason = "tool_calls" if parser.has_tool_calls else ("stop" if stop else "length")
        usage = dict(prompt_tokens=len(req.ids), completion_tokens=count,
                     total_tokens=len(req.ids)+count,
                     prompt_tokens_details=dict(cached_tokens=self.decoder.cached_tokens))
        self.last = dict(request=request, usage=usage, trace_sha256=trace.hexdigest())
        if req.stream:
            yield chunk({}, reason)
            if req.usage:
                yield dict(common, object="chat.completion.chunk", choices=[], usage=usage)
        else:
            message = parser.message()
            if not parser.has_tool_calls and message["content"] is None:
                message["content"] = ""
            yield dict(common, object="chat.completion", usage=usage, choices=[
                dict(index=0, message=message, finish_reason=reason)])


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):
        pass

    def _headers(self, status, size=None):
        self.send_response(status)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        if size is None:
            self.send_header("Content-Type", "text/event-stream")
        else:
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(size))
        self.end_headers()
        self.close_connection = True

    def send_json(self, obj, status=200):
        data = _json(obj)
        self._headers(status, len(data))
        self.wfile.write(data)

    def reject(self, status, message):
        self.send_json({"error": {"message": message, "type": "invalid_request_error"
                                 if status < 500 else "server_error"}}, status)

    def _route(self):
        if self.headers.get("Origin") or self.headers.get("Host", "").split(":")[0] not in (
                "localhost", "127.0.0.1"):
            return None
        return urlsplit(self.path).path

    def do_GET(self):
        route = self._route()
        if route == "/health":
            self.send_json({"status": "ok"})
        elif route == "/v1/models":
            self.send_json(dict(object="list", data=[dict(id=MODEL, object="model",
                           owned_by="trepannink", created=self.server.created,
                           max_model_len=self.server.chat.decoder.capacity)]))
        else:
            self.reject(404, "Unknown endpoint")

    def cancelled(self):
        if not select.select([self.connection], [], [], 0)[0]:
            return False
        return not self.connection.recv(1, socket.MSG_PEEK)

    def do_POST(self):
        if self._route() != "/v1/chat/completions":
            return self.reject(404, "Unknown endpoint")
        app = self.server.chat
        if not app.admission.acquire(blocking=False):
            return self.reject(429, "Full request queue")
        try:
            self._chat(app)
        except (ConnectionError, TimeoutError):
            pass
        finally:
            app.admission.release()

    def _chat(self, app):
        try:
            if (self.headers.get_content_type() != "application/json" or
                    self.headers.get("Transfer-Encoding") or
                    len(self.headers.get_all("Content-Length", [])) != 1):
                raise ValueError()
            size = int(self.headers["Content-Length"])
            if not 0 < size <= MAX_BODY:
                raise ValueError()
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError()
            req = plan(json.loads(raw), app.tokenizer, app.decoder.capacity, vision=app.vision is not None)
        except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
            return self.reject(400, "Invalid chat, unsupported option or context limit exceeded")
        started = False
        try:
            with (nullcontext() if getattr(app.decoder, "continuous", False) else app.owner):
                if self.cancelled():
                    return
                with closing(app.complete(req, self.cancelled)) as events:
                    if not req.stream:
                        result, = events
                        return self.send_json(result)
                    self._headers(200)
                    started = True
                    for event in events:
                        self.wfile.write(b"data: " + _json(event) + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
        except ConnectionError:
            raise
        except Exception as exc:
            print("Generation failed:", type(exc).__name__, flush=True)
            if not started:
                self.reject(500, "Generation failed")
            # A truncated stream must never report successful completion.


class Server(ThreadingHTTPServer):
    daemon_threads = False
    block_on_close = True

    def __init__(self, chat, port):
        self.chat = chat
        self.created = int(time.time())
        super().__init__(("127.0.0.1", port), Handler)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--port", type=int, default=8104)
    p.add_argument("--capacity", type=int, default=8192)
    p.add_argument("--release-file-cache", action="store_true",
                   help="advise Linux to release clean shard pages after verification and copying")
    p.add_argument("--packing", choices=("none", "head", "attention", "both"), default="both")
    p.add_argument("--head-dtype", choices=("float32", "bfloat16"), default="float32",
                   help="output head precision (default float32)")
    sampling = p.add_mutually_exclusive_group()
    sampling.add_argument("--cpu-sampling", action="store_true")
    sampling.add_argument("--small-nucleus", action="store_true",
                          help="try the short CUDA list before the full sort for top-p sampling")
    p.add_argument("--block-prefill", action=argparse.BooleanOptionalAction, default=True,
                   help="batch prompt tokens and predict from the final text block (default on)")
    p.add_argument("--tensor-prefill", action="store_true",
                   help="experimental 2048-row BF16 tensor-core prefill, changes numerical results")
    p.add_argument("--nvfp4-prefill", action="store_true",
                   help="use NVFP4 activations for wide NVFP4 experts with --tensor-prefill")
    p.add_argument("--partial-tiles", action="store_true",
                   help="finish prompts of over 32 tokens in the wide pass with --nvfp4-prefill, "
                        "changes numerical results")
    p.add_argument("--compact-decode", action="store_true",
                   help="lossless packed keys and expert scales with --nvfp4-prefill and --lanes 4")
    p.add_argument("--linear-continuations", action="store_true",
                   help="use contiguous attention for continuations of 256+ prefill rows with "
                        "--partial-tiles, changes numerical results")
    p.add_argument("--observe", type=Path, help="new private JSONL file for decision measurements")
    p.add_argument("--ink-8859-1", action="store_true",
                   help="experimental reduced output head, changes sampling and removes omitted logits")
    p.add_argument("--vision", action="store_true")
    p.add_argument("--lanes", type=int, choices=(1, 2, 4), default=1,
                   help="number of simultaneous text decoding slots")
    p.add_argument("--no-fork-cache", action="store_true",
                   help="disable four-lane user-turn checkpoints for prefill comparisons")
    args = p.parse_args()
    fork_cache = args.lanes == 4 and not args.no_fork_cache
    if args.nvfp4_prefill and not args.tensor_prefill:
        p.error("--nvfp4-prefill requires --tensor-prefill")
    if args.tensor_prefill and not args.block_prefill:
        p.error("--tensor-prefill requires block prefill")
    if args.partial_tiles and not args.nvfp4_prefill:
        p.error("--partial-tiles requires --nvfp4-prefill")
    if args.linear_continuations and not args.partial_tiles:
        p.error("--linear-continuations requires --partial-tiles")
    if args.compact_decode and not (args.nvfp4_prefill and args.lanes == 4 and args.capacity <= 16384):
        p.error("--compact-decode requires --nvfp4-prefill, --lanes 4 and --capacity of at most 16384")
    if args.lanes > 1 and args.vision:
        p.error("multi-lane scheduling currently accepts text only")
    if _digest(args.model/"config.json") != RELEASE:
        p.error("only the release checkpoint is eligible for the chat service")
    from tokenizers import Tokenizer
    from .gpu_sampling import GpuSampler
    with ExitStack() as stack:
        d = stack.enter_context(Decoder(args.model, args.capacity, packing=args.packing,
                                        head_dtype=args.head_dtype, ink_8859_1=args.ink_8859_1,
                                        prefill_window=2048 if args.tensor_prefill else None,
                                        mma_attention=args.tensor_prefill,
                                        nvfp4_prefill=args.nvfp4_prefill,
                                        row_major_experts=args.nvfp4_prefill and args.lanes == 4,
                                        compact_decode=args.compact_decode, partial_tiles=args.partial_tiles,
                                        linear_continuations=args.linear_continuations,
                                        block_prefill=args.block_prefill, release_file_cache=args.release_file_cache))
        codec = Tokenizer.from_file(str(args.model/"tokenizer.json"))
        codec.encode_special_tokens = True
        sampler = None if args.cpu_sampling else stack.enter_context(GpuSampler(small_nucleus=args.small_nucleus))
        if args.lanes > 1:
            from .batch import Continuous
            d = stack.enter_context(Continuous(d, width=args.lanes, snapshots=args.lanes == 4,
                                              fork_cache=fork_cache))
        observer = None
        if args.observe:
            from .observe import observe
            fd = os.open(args.observe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            out = stack.enter_context(os.fdopen(fd, "wb", buffering=0))
            def observer(row):
                frame = observe(row)
                _, scores = row.arrays()
                top = [float(scores[row.score_index(i)]) for i in frame["top5_ids"]]
                frame.update(request=str(row.request), head_dtype=args.head_dtype,
                             tensor_prefill=args.tensor_prefill,
                             nvfp4_prefill=args.nvfp4_prefill, lanes=args.lanes, fork_cache=fork_cache,
                             top5_offsets=[s - top[0] for s in top],
                             sampled=bool(row.settings.temperature), retained=row.retained)
                for name in ("small_nucleus", "partial_tiles", "compact_decode", "linear_continuations"):
                    if getattr(args, name):
                        frame[name] = True
                data = _json(frame) + b"\n"
                if out.write(data) != len(data):
                    raise OSError("incomplete observation")
        encoder = None
        if args.vision:
            from .vision import VisionEncoder
            encoder = VisionEncoder(args.model)
        server = stack.enter_context(Server(Chat(d, codec, sampler, observer, encoder, lanes=args.lanes), args.port))
        print(f"Release ready at http://127.0.0.1:{server.server_port}/v1 "
              f"(head_dtype={args.head_dtype}, tensor_prefill={args.tensor_prefill}, "
              f"nvfp4_prefill={args.nvfp4_prefill}, lanes={args.lanes}, fork_cache={fork_cache}, "
              f"partial_tiles={args.partial_tiles}, compact_decode={args.compact_decode}, "
              f"linear_continuations={args.linear_continuations}, "
              f"small_nucleus={args.small_nucleus}, ink_8859_1={args.ink_8859_1})",
              flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
