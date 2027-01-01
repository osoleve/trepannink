"""Loopback completions adapter for the four-client study. No tool dispatch."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
import json
from pathlib import Path
from threading import Thread
from time import perf_counter_ns as clock

from bench.check_four import verify
from bench.last_note import MODEL, SETTINGS, check, replay
from bench.token_stream import Reader, digest
from trepannink.batch import Continuous
from trepannink.chat import STOP_IDS
from trepannink.engine import row_bytes
from trepannink.output import metadata
from trepannink.gpu_sampling import GpuSampler
from trepannink.loop import _digest
from trepannink.native import Decoder, library_path
from trepannink.sampling import Settings
from trepannink.serve import RELEASE


class TimedLanes:
    """Attribute the GPU owner's wall time to forward passes or other work."""
    def __init__(self, lanes):
        self.lanes = lanes
        self.ticks = []
        self.rounds = []

    def on_round(self, held, prefill, decode):
        self.rounds.append((held, prefill, decode))

    def __getattr__(self, name):
        return getattr(self.lanes, name)

    def step(self, inputs, **kwargs):
        start = clock()
        result = self.lanes.step(inputs, **kwargs)
        self.ticks.append(("step", len(inputs), start, clock()))
        return result

    def prefill(self, slot, ids, request):
        start = clock()
        self.lanes.prefill(slot, ids, request)
        self.ticks.append(("prefill", len(ids), start, clock()))


def handler(engine, sampler, tok, folder, *, direct=False):
    serial = count(1)

    class Adapter(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != "/v1/completions":
                return self.send_error(404)
            n = int(self.headers.get("Content-Length", "0"))
            check(0 < n < 1_000_000, "bad body length")
            data = json.loads(self.rfile.read(n))
            ids = data["prompt"]
            limit = data["max_tokens"]
            seed = data["seed"]
            salt = data["cache_salt"]
            check(data["model"] == MODEL and data["add_special_tokens"] is False
                  and data["skip_special_tokens"] is False and 0 < limit <= SETTINGS["max_tokens"]
                  and isinstance(salt, str) and salt, "unsupported request")
            settings = Settings(data["temperature"], data["top_p"])
            request = next(serial)
            ignore = data.get("ignore_eos", False)
            rows = engine.generate(ids, settings=settings, steps=limit, seed=seed, request=request,
                                   incremental=True, pipeline=False, cancelled=lambda: False,
                                   sampler=sampler, image_embeddings=None, ignore_eos=ignore,
                                   cache_salt=salt)
            tokens = []
            with Reader(folder, request, ids, settings=settings, seed=seed, direct=direct,
                        output_map=engine.output_map) as reader:
                for row in rows:
                    reader.add(row)
                    tokens.append(row.token)
            stopped = not ignore and tokens[-1] in STOP_IDS
            check(stopped or len(tokens) == limit, "short generation")
            text = tok.decode(tokens[:-1] if stopped else tokens, skip_special_tokens=False)
            size = reader.path.with_suffix(".bin").stat().st_size
            check(size == (row_bytes(engine.output_map)+4)*len(tokens), "bad capture size")
            receipt = dict(request=request, cached=engine.cached_tokens, records=len(tokens),
                           sha256=reader.trace.hexdigest(), bytes=size, output=digest(tokens))
            if engine.output_map:
                receipt.update(metadata())
            choice = dict(finish_reason="stop" if stopped else "length", text=text, token_ids=tokens)
            response = json.dumps(dict(choices=[choice], receipt=receipt,
                                       usage=dict(prompt_tokens=len(ids), completion_tokens=len(tokens),
                                                  total_tokens=len(ids)+len(tokens)))).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    return Adapter


@contextmanager
def candidate(model, folder, capacity=8448, *, row_major=True, fork_cache=True, direct=False, compact=False,
              partial_tiles=False, linear_continuations=False, small_nucleus=False, ink_8859_1=False):
    from tokenizers import Tokenizer
    check(_digest(model/"config.json") == RELEASE, "release checkpoint only")
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    tok.encode_special_tokens = True
    folder.mkdir(mode=0o700)
    with (Decoder(model, capacity, block_prefill=True, release_file_cache=True, ink_8859_1=ink_8859_1,
                  head_dtype="float32", prefill_window=2048, mma_attention=True, partial_tiles=partial_tiles,
                  linear_continuations=linear_continuations,
                  nvfp4_prefill=True, row_major_experts=row_major, compact_decode=compact) as decoder,
          GpuSampler(small_nucleus=small_nucleus) as sampler):
        if decoder.output_map:
            decoder.output_map.write(folder)
        lanes = TimedLanes(verify(decoder))
        with (Continuous(decoder, lanes=lanes, width=4, snapshots=True, fork_cache=fork_cache,
                         on_round=lanes.on_round) as engine,
              ThreadingHTTPServer(("127.0.0.1", 0), handler(engine, sampler, tok, folder, direct=direct)) as server):
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield server.server_port
            finally:
                server.shutdown()
                thread.join()
                with (folder/"ticks.json").open("x") as f:
                    json.dump(lanes.ticks, f)
                with (folder/"rounds.json").open("x") as f:
                    json.dump(lanes.rounds, f)
                if lanes.feedback:
                    with (folder/"feedback.json").open("x") as f:
                        json.dump(lanes.feedback_counts(), f)


def sampler_digest():
    return _digest(Path(__file__).resolve().parents[1]/"native/sampler/libinksampler.so")


def run(queue, model, out, *, row_major=True, fork_cache=True, direct=False, compact=False,
        partial_tiles=False, linear_continuations=False, small_nucleus=False, ink_8859_1=False):
    folder = out.with_suffix(".captures")
    build = _digest(library_path(ink_8859_1))
    sampler = sampler_digest() if small_nucleus else None
    with candidate(model, folder, row_major=row_major, fork_cache=fork_cache, direct=direct, compact=compact,
                   partial_tiles=partial_tiles, linear_continuations=linear_continuations,
                   small_nucleus=small_nucleus, ink_8859_1=ink_8859_1) as port:
        replay(queue, port, out, "candidate", build, fork_cache=fork_cache, row_major=row_major,
               direct=direct, compact=compact, partial_tiles=partial_tiles, linear_continuations=linear_continuations,
               small_sampler=sampler, ink_8859_1=ink_8859_1)
