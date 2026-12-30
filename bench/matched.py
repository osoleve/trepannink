"""Exact continuation screen on one GB10, serialized streaming loopback."""
from argparse import ArgumentParser
from http.client import HTTPConnection
from http.server import HTTPServer
import json
import os
from pathlib import Path
import secrets
from threading import Thread
from time import perf_counter_ns as clock, sleep

from bench import score, token_stream
from bench.sequences import cases
from bench.token_stream import digest, request_body
from trepannink.chat import ChatDecoder
from trepannink.engine import ROW_BYTES
from trepannink.loop import _TOKENIZER, _digest
from trepannink.native import Decoder
from trepannink.serve import RELEASE


def need(condition, message):
    if not condition:
        raise ValueError(message)


def counters(port):
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/metrics")
        response = conn.getresponse()
        need(response.status == 200, "baseline metrics unavailable")
        lines = response.read().decode().splitlines()
        def read(metric):
            values = [float(line.split()[-1]) for line in lines if line.startswith("vllm:"+metric+"_total{")]
            need(len(values) == 1 and values[0].is_integer(), "ambiguous baseline counters")
            return int(values[0])
        return read("prefix_cache_queries"), read("prefix_cache_hits")
    finally:
        conn.close()


def check_call(tok, answer):
    parser = ChatDecoder(tok, tool_names={"lookup_color"})
    for token in [200001] + answer:
        parser.feed(token)
    need(len(parser.calls) == 1 and parser.done, "missing complete tool call")
    fn = parser.calls[0]["function"]
    need(fn["name"] == "lookup_color" and json.loads(fn["arguments"]) == {"item": "cube"},
         "wrong tool name or arguments")


def stream(port, ids, count, salt):
    start = clock()
    conn = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        body = json.dumps(request_body(ids, count, salt)).encode()
        conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        need(response.status == 200 and response.getheader("Content-Type", "").startswith("text/event-stream"),
             f"bad streaming response {response.status}")
        output, times, prompt, finish, usage, receipt = [], [], None, None, None, None
        done = False
        for line in response:
            if not line.strip():
                continue
            need(not done and line.startswith(b"data: "), "invalid stream")
            if line.strip() == b"data: [DONE]":
                done = True
                continue
            event = json.loads(line[6:])
            need(event["model"] == "inkling-2-mini", "wrong model")
            if event.get("usage"):
                need(usage is None, "repeated usage")
                usage = event["usage"]
                receipt = event.get("receipt")
            for choice in event["choices"]:
                need(choice["index"] == 0 and finish is None, "unexpected choice")
                if choice.get("prompt_token_ids") is not None:
                    need(prompt is None, "repeated prompt")
                    prompt = choice["prompt_token_ids"]
                chunk = choice.get("token_ids") or []
                output.extend(chunk)
                times.extend([clock()]*len(chunk))
                finish = choice["finish_reason"]
        need(done and finish == "length" and prompt == ids and usage and usage["prompt_tokens"] == len(ids)
             and usage["completion_tokens"] == count == len(output), "incomplete request")
        return prompt, output, receipt, start, times[0], times[-1]
    finally:
        conn.close()


def request(port, arm, name, ids, expected, cached, salt, tok, checksums, evidence, repeat):
    before = counters(port) if arm == "vllm" else None
    prompt, output, receipt, start, first, last = stream(port, ids, len(expected), salt)
    need(output == expected, f"{arm} {name} output mismatch")
    if name == "lookup":
        check_call(tok, output)
    trace = None
    if arm == "candidate":
        need(receipt and receipt["cached"] == cached and receipt["records"] == len(output)
             and receipt["bytes"] == len(output)*(ROW_BYTES+4)
             and checksums.setdefault(name, receipt["sha256"]) == receipt["sha256"], "trace mismatch")
        trace = dict(produced=len(output), consumed=receipt["records"], dropped=0,
                     bytes=receipt["bytes"], verified=True, drained_ns=clock())
    else:
        need(receipt is None, "unexpected baseline trace")
    row = dict(case=name, arm=arm, repeat=repeat, start_ns=start, first_ns=first, last_ns=last,
               prompt_tokens=len(prompt), prompt_sha256=digest(prompt), prefix_tokens=cached,
               decode_tokens=len(output), output_sha256=digest(output), ok=True, trace=trace)
    row["done_ns"] = clock()
    after = counters(port) if before else None
    evidence.write(json.dumps(dict(case=name, repeat=repeat, arm=arm, prompt=prompt, tokens=output,
                                   before=before, after=after, receipt=receipt))+"\n")
    evidence.flush()
    if before:
        need((after[0]-before[0], after[1]-before[1]) == (len(prompt), cached),
             f"unmatched cache or concurrent traffic {before} {after}")
    return row


def plan_for(args, tasks):
    entries = []
    for key, (ids, answer) in tasks.items():
        entries.append(dict(id=key, workload="tool" if key == "lookup" else "text",
                            prefix="warm" if key == "lookup" else "cold",
                            prefix_tokens=128 if key == "lookup" else 0, prompt_tokens=len(ids),
                            prompt_sha256=digest(ids), decode_tokens=len(answer), expected_sha256=digest(answer)))
    root = Path(__file__).resolve().parents[1]
    files = [Path(__file__), Path(token_stream.__file__), root/"trepannink/observe.py",
             root/"trepannink/native.py", root/"bench/sequences.py"]
    import hashlib
    pin = hashlib.sha256("".join(map(_digest, files)).encode()).hexdigest()
    return dict(schema=score.V3, source="measured", scope="exact_service_continuation",
                model="Inkling-2-Mini", revision=args.revision, tokenizer_sha256=_TOKENIZER,
                precision=dict(weights="release NVFP4/MXFP8 experts", head="FP32",
                               vllm="quantized expert activations",
                               candidate=("NVFP4 for wide NVFP4 layers, BF16 elsewhere"
                                          if getattr(args, "nvfp4_prefill", False) else "BF16 expert activations") +
                               ("; tensor prefill 2048" if getattr(args, "tensor_prefill", False) else "")),
                device="GB10", host=args.host, sampling="greedy", vllm_build=args.baseline_build,
                candidate_build=_digest(root/"native/decode/libtrepannink.so"), trace_spec_sha256=pin,
                repeats=args.repeats, cases=entries)


def measure(args, tok, tasks, plan, port, stream_file, evidence):
    ports = dict(vllm=args.port, candidate=port)
    checksums = {}
    for case in plan["cases"]:
        name = case["id"]
        ids, expected = tasks[name]
        cached = case["prefix_tokens"]
        salt = secrets.token_hex(16)
        if cached:
            for arm in score.ARMS:
                stream(ports[arm], ids, 1, salt)
        for trial in range(-1, args.repeats):
            for arm in (score.ARMS if trial < 0 or trial % 2 == 0 else reversed(score.ARMS)):
                if args.spaced_count:
                    sleep(.25)  # Outside the timer for both arms, including warm-up.
                row = request(ports[arm], arm, name, ids, expected, cached,
                              salt if cached else secrets.token_hex(16), tok, checksums, evidence, trial)
                print(name, trial, arm, round((row["done_ns"]-row["start_ns"])/1e6, 2), flush=True)
                if trial >= 0:
                    stream_file.write(json.dumps(row)+"\n")
                    stream_file.flush()


def short_counts(tasks):
    """Two shorter cold prompts with the same 48-token generation budget."""
    prompt, answer = tasks["count"]
    sequence = prompt + answer
    need(len(prompt) == 14 and len(answer) == 48, "unexpected counting fixture")
    return {f"count-{n}": (sequence[:n], sequence[n:n+len(answer)]) for n in (5, 8)}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--baseline-build", required=True)
    p.add_argument("--host", required=True, help="anonymous label for this single machine")
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--tensor-prefill", action="store_true")
    p.add_argument("--nvfp4-prefill", action="store_true")
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--include-short", action="store_true",
                           help="also time five- and eight-ID counting prompts")
    selection.add_argument("--spaced-count", action="store_true",
                           help="only the original count fixture, with 250 ms idle before each request")
    args = p.parse_args()
    if args.nvfp4_prefill and not args.tensor_prefill:
        p.error("--nvfp4-prefill needs --tensor-prefill")
    os.umask(0o077)
    from tokenizers import Tokenizer
    need(_digest(args.model/"config.json") == RELEASE, "expected release")
    args.out.mkdir(mode=0o700)
    with Decoder(args.model, 512, packing="both", block_prefill=True,
                 prefill_window=2048 if args.tensor_prefill else None, mma_attention=args.tensor_prefill,
                 nvfp4_prefill=args.nvfp4_prefill,
                 release_file_cache=True, head_dtype="float32") as d:
        tok = Tokenizer.from_file(str(args.model/"tokenizer.json"))
        tok.encode_special_tokens = True
        tasks = {k: pair for k, pair in cases(args.model).items() if pair[1]}
        if args.include_short:
            tasks.update(short_counts(tasks))
        if args.spaced_count:
            tasks = {"count": tasks["count"]}
        plan = plan_for(args, tasks)
        score.check_plan(plan)
        with (args.out/"pairs.jsonl").open("x") as results, (args.out/"evidence.jsonl").open("x") as evidence:
            results.write(json.dumps(plan)+"\n")
            results.flush()
            os.fsync(results.fileno())
            print("plan", _digest(args.out/"pairs.jsonl"), flush=True)
            with HTTPServer(("127.0.0.1", 0), token_stream.handler(d, tok, args.out)) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    measure(args, tok, tasks, plan, server.server_port, results, evidence)
                finally:
                    server.shutdown()
                    thread.join()


if __name__ == "__main__":
    main()
