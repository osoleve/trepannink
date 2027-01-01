"""Real loopback HTTP with deterministic synthetic prompt and generation IDs."""
from contextlib import closing, redirect_stderr
import base64
import hashlib
from http.client import HTTPConnection
from io import BytesIO, StringIO
import json
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from trepannink import serve
from trepannink.loop import _WEIGHTS_BY_CONFIG


CHAT = "/v1/chat/completions"


def _body(**kwargs):
    return {"model": serve.MODEL, "messages": [{"role": "user", "content": "Hi"}], **kwargs}


def _block(kind, text, author=""):
    return [200001, *author.encode(), kind, *text.encode(), 200010]


class ByteTokenizer:
    encode_special_tokens = True

    def encode(self, text, add_special_tokens):
        return SimpleNamespace(ids=list(text.encode()))

    def decode(self, ids, skip_special_tokens):
        return bytes(ids).decode(errors="replace")


class SyntheticDecoder:
    capacity = 1024
    cached_tokens = 2

    def __init__(self):
        self.tokens = _block(200004, "🌱") + [200006]
        self.calls = []
        self.closed = False

    def generate(self, ids, **options):
        self.calls.append((ids, options))
        try:
            for i, token in enumerate(self.tokens[:options["steps"]]):
                yield SimpleNamespace(request=options["request"], step=i, position=len(ids)+i-1,
                                      token=token, payload=b"fake")
        finally:
            self.closed = True


class LoopbackTest(unittest.TestCase):
    def setUp(self):
        self.decoder = SyntheticDecoder()
        self.observed = []
        self.app = serve.Chat(self.decoder, ByteTokenizer(), observer=self.observed.append)
        self.server = serve.Server(self.app, 0)
        self.addCleanup(self.server.server_close)
        worker = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .01})
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(self.server.shutdown)

    def request(self, body=None, path=CHAT, **headers):
        with closing(HTTPConnection(*self.server.server_address, timeout=5)) as conn:
            if body is None:
                conn.request("GET", path, headers=headers)
            else:
                raw = body if isinstance(body, bytes) else json.dumps(body).encode()
                headers.setdefault("Content-Type", "application/json")
                conn.request("POST", path, raw, headers=headers)
            with conn.getresponse() as response:
                self.assertEqual(response.headers.get("Cache-Control"), "no-store")
                if response.headers.get_content_type() == "text/event-stream":
                    return response.status, response.read()
                self.assertEqual(response.headers.get_content_type(), "application/json")
                return response.status, json.load(response)

    def stream(self, **kwargs):
        status, raw = self.request(_body(stream=True, **kwargs))
        self.assertEqual(status, 200)
        events = raw.split(b"\n\n")
        self.assertEqual(events[-2:], [b"data: [DONE]", b""])
        self.assertTrue(all(e.startswith(b"data: ") for e in events[:-2]))
        chunks = [json.loads(e[6:]) for e in events[:-2]]
        self.assertEqual(len({c["id"] for c in chunks}), 1)
        self.assertTrue(all(c["object"] == "chat.completion.chunk" for c in chunks))
        self.assertEqual(chunks[0]["choices"][0]["delta"], {"role": "assistant"})
        return chunks

    def test_metadata_and_routes(self):
        self.assertEqual(self.request(path="/health"), (200, {"status": "ok"}))
        status, models = self.request(path="/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual([m["id"] for m in models["data"]], ["inkling-2-mini"])
        self.assertEqual(models["data"][0]["max_model_len"], self.decoder.capacity)
        # Header-only rejections close without reading a body. Keep these
        # requests empty so a late body write cannot race the close on Windows.
        for path in ("/", "/v1/completions"):
            self.assertEqual(self.request(b"", path)[0], 404)
        for headers in ({"Host": "example.invalid"}, {"Origin": "https://example.invalid"}):
            self.assertEqual(self.request(b"", **headers)[0], 404)
        self.assertFalse(self.decoder.calls)

    def test_seeded_completion_and_trace(self):
        status, data = self.request(_body(seed=-7, temperature=.3, top_p=.8, max_completion_tokens=16))
        self.assertEqual(status, 200)
        self.assertEqual(data["object"], "chat.completion")
        self.assertEqual(data["choices"], [dict(index=0, finish_reason="stop",
                                                message=dict(role="assistant", content="🌱"))])
        (ids, options), = self.decoder.calls
        self.assertEqual(options["seed"], -7)
        self.assertEqual(options["steps"], 16)
        self.assertEqual(options["settings"], serve.Settings(.3, .8))
        self.assertEqual(data["id"], f'chatcmpl-{options["request"]:016x}')
        n = len(self.decoder.tokens)
        self.assertEqual(data["usage"], dict(prompt_tokens=len(ids), completion_tokens=n,
                                            total_tokens=n+len(ids), prompt_tokens_details={"cached_tokens": 2}))
        self.assertEqual([row.token for row in self.observed], self.decoder.tokens)
        trace = b"".join(b"fake" + t.to_bytes(4, "little") for t in self.decoder.tokens)
        self.assertEqual(self.app.last["trace_sha256"], hashlib.sha256(trace).hexdigest())

    def test_calls_respect_declarations_parallel_limit_and_cutoff(self):
        tools = [{"type": "function", "function": {"name": "size"}}]
        call = _block(200049, '{"name":"size","args":{}}', "size")
        other = _block(200049, '{"name":"delete","args":{}}', "delete")
        for tokens, allowed in ((other+[199999], 0), (call[:-1], 0),
                                (call[:-1]+[199999], 1), (other+call+call+[199999], 1)):
            self.decoder.tokens = tokens
            status, data = self.request(_body(tools=tools, parallel_tool_calls=False,
                                              max_tokens=len(tokens)))
            self.assertEqual(status, 200)
            calls = data["choices"][0]["message"].get("tool_calls", [])
            self.assertEqual([c["function"]["name"] for c in calls], ["size"] * allowed)

    def test_stream_reasoning_and_parallel_tools(self):
        self.decoder.tokens = (_block(200008, "hmm") + _block(200004, "📏")
                               + _block(200049, '{"name":"size","args":{"x":3}}', "size")
                               + _block(200049, '{"name":"size","args":{"x":4}}', "size")
                               + [199999])
        chunks = self.stream(tools=[{"type": "function", "function": {"name": "size"}}],
                             stream_options={"include_usage": True})
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], len(self.decoder.tokens))
        choices = [c["choices"][0] for c in chunks[:-1]]
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
        deltas = [c["delta"] for c in choices]
        self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "hmm")
        self.assertEqual("".join(d.get("content", "") for d in deltas), "📏")
        calls = [call for d in deltas for call in d.get("tool_calls", [])]
        self.assertEqual([c["index"] for c in calls], [0, 1])
        self.assertEqual(len({c["id"] for c in calls}), 2)
        self.assertEqual([c["function"] for c in calls], [
            {"name": "size", "arguments": '{"x":3}'}, {"name": "size", "arguments": '{"x":4}'}])

    def test_length_and_no_usage(self):
        self.decoder.tokens = _block(200004, "abcdef") + [200006]
        chunks = self.stream(max_tokens=4, temperature=0)
        self.assertTrue(all("usage" not in c for c in chunks))
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks), "ab")
        self.assertEqual(self.app.last["usage"]["completion_tokens"], 4)

    def test_validation_and_queue(self):
        for body in (b"{", _body(model="tml-d24"), _body(stream=1), _body(n=2),
                     _body(max_tokens=1, max_completion_tokens=2), _body(max_tokens=1024),
                     _body(seed=True), _body(top_p=0), _body(store=True),
                     _body(stream_options=False), _body(stream_options=[]), _body(stream_options=""),
                     _body(stream_options={"include_usage": "yes"})):
            with self.subTest(body=body):
                status, err = self.request(body)
                self.assertEqual(status, 400)
                self.assertEqual(err["error"]["type"], "invalid_request_error")
        self.assertEqual(self.request(b"", **{"Content-Type": "text/plain"})[0], 400)
        # A previous request can still be returning its slot after its
        # response bytes arrive. Exercise real saturation on the same pool.
        for _ in range(4):
            self.assertTrue(self.app.admission.acquire(timeout=2))
            self.addCleanup(self.app.admission.release)
        self.assertEqual(self.request(b"")[0], 429)
        self.assertFalse(self.decoder.calls)

    def test_waiting_requests_scale_with_lanes(self):
        for lanes, limit in ((1, 4), (2, 4), (4, 8)):
            with self.subTest(lanes=lanes):
                app = serve.Chat(SyntheticDecoder(), ByteTokenizer(), lanes=lanes)
                taken = [app.admission.acquire(blocking=False) for _ in range(limit+1)]
                self.assertEqual(taken, [True]*limit + [False])

    def test_remote_image_rejected_with_and_without_vision(self):
        image = {"type": "image_url", "image_url": {"url": "https://example.invalid/photo.png"}}
        body = _body(messages=[{"role": "user", "content": [image]}])
        self.assertEqual(self.request(body)[0], 400)
        self.app.vision = Mock()
        self.assertEqual(self.request(body)[0], 400)
        self.app.vision.encode.assert_not_called()
        self.assertFalse(self.decoder.calls)

    def test_inline_image_alignment(self):
        from PIL import Image
        import numpy as np

        buf = BytesIO()
        Image.new("RGB", (41, 40), "blue").save(buf, "PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        part = {"type": "image_url", "image_url": {"url": url}}
        rows = np.zeros((2, 2304), dtype=np.uint16)
        self.app.vision = Mock()
        self.app.vision.encode.return_value = rows
        status, data = self.request(_body(messages=[{"role": "user", "content": [part]}]))
        self.assertEqual(status, 200)
        (ids, options), = self.decoder.calls
        self.assertEqual(ids[-5:], [200000, 200005, 200054, 200054, 200010])
        self.assertIs(options["image_embeddings"], rows)
        self.assertEqual(data["usage"]["prompt_tokens"], len(ids))
        self.app.vision.encode.assert_called_once()
        self.assertEqual(self.app.vision.encode.call_args.args[0][0].count, 2)

    def test_rows_after_termination_are_rejected(self):
        generate = self.decoder.generate

        def overrun(ids, **options):
            options["steps"] = len(self.decoder.tokens)
            yield from generate(ids, **options)

        self.decoder.generate = overrun
        with patch("trepannink.serve.print"):
            for tokens, limit in (([200001, 200006], 1), ([200006, 200006], 2)):
                self.decoder.tokens = tokens
                status, data = self.request(_body(max_tokens=limit))
                self.assertEqual(status, 500)
                self.assertEqual(data["error"]["type"], "server_error")
                self.assertIsNone(self.app.last)

    def test_incomplete_generation_never_reports_success(self):
        self.decoder.tokens = [200001, 200004, 65]
        with patch("trepannink.serve.print"):
            status, data = self.request(_body())
            self.assertEqual(status, 500)
            self.assertEqual(data["error"]["type"], "server_error")
            status, raw = self.request(_body(stream=True))
        self.assertEqual(status, 200)
        self.assertIn(b'"content":"A"', raw)
        self.assertNotIn(b"[DONE]", raw)
        self.assertIsNone(self.app.last)

    def test_cancellation_closes_generation(self):
        # Inject cancellation at a deterministic token boundary, independent
        # of the host TCP stack's timing of disconnect notifications.
        with patch.object(serve.Handler, "cancelled", lambda handler: bool(handler.server.chat.decoder.calls)):
            status, raw = self.request(_body(stream=True))
        self.assertEqual(status, 200)
        self.assertIn(b'"role":"assistant"', raw)
        self.assertNotIn(b"[DONE]", raw)
        self.assertTrue(self.decoder.closed)
        self.assertFalse(self.observed)
        self.assertIsNone(self.app.last)
        self.assertEqual(self.request(_body())[0], 200)


class ServiceGuardTest(unittest.TestCase):
    def test_research_config_rejected_before_decoder(self):
        research, = set(_WEIGHTS_BY_CONFIG) - {serve.RELEASE}
        stderr = StringIO()
        with (patch.object(sys, "argv", ["serve", "synthetic-model"]),
              patch.object(serve, "_digest", return_value=research),
              patch.object(serve, "Decoder") as decoder,
              redirect_stderr(stderr), self.assertRaises(SystemExit) as exit_info):
            serve.main()
        self.assertEqual(exit_info.exception.code, 2)
        self.assertIn("release checkpoint", stderr.getvalue())
        decoder.assert_not_called()

    def _main(self, *flags):
        """Parsed options reach a decoder stub. No checkpoint or socket is opened."""
        class Opened(Exception):
            pass
        stderr = StringIO()
        with (patch.object(sys, "argv", ["serve", "synthetic-model", *flags]),
              patch.dict(sys.modules, tokenizers=Mock()),
              patch.object(serve, "_digest", return_value=serve.RELEASE),
              patch.object(serve, "Decoder", side_effect=Opened) as decoder, redirect_stderr(stderr)):
            try:
                serve.main()
            except Opened:
                return decoder.call_args.kwargs, ""
            except SystemExit as exc:
                self.assertEqual(exc.code, 2)
                decoder.assert_not_called()
                return None, stderr.getvalue()
        self.fail("server started without a decoder")

    def test_speed_options_reach_decoder(self):
        wide = ("--tensor-prefill", "--nvfp4-prefill")
        for flags, partial, compact in (((), False, False), (wide, False, False),
                                        ((*wide, "--partial-tiles"), True, False),
                                        ((*wide, "--partial-tiles", "--linear-continuations"), True, False),
                                        ((*wide, "--lanes", "4"), False, False),
                                        ((*wide, "--lanes", "4", "--partial-tiles", "--compact-decode"), True, True)):
            with self.subTest(flags=flags):
                options, _ = self._main(*flags)
                self.assertEqual((options["partial_tiles"], options["compact_decode"]), (partial, compact))
                self.assertIs(options["linear_continuations"], "--linear-continuations" in flags)

    def test_speed_option_requirements(self):
        wide = ("--tensor-prefill", "--nvfp4-prefill")
        for flags in (("--partial-tiles",), ("--tensor-prefill", "--partial-tiles"),
                      (*wide, "--linear-continuations"),
                      ("--lanes", "4", "--compact-decode"), (*wide, "--compact-decode"),
                      (*wide, "--lanes", "2", "--compact-decode"),
                      (*wide, "--lanes", "4", "--capacity", "16385", "--compact-decode")):
            with self.subTest(flags=flags):
                options, error = self._main(*flags)
                self.assertIsNone(options)
                self.assertIn(f"{flags[-1]} requires", error)
