"""GB10 calibration and release projection replay. See bench/roofline.md."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time


@contextmanager
def sampling(path, sudo):
    command = (["sudo", "-n"] if sudo else []) + ["./counters"]
    with path.open("wb") as f, subprocess.Popen(command, stdin=subprocess.PIPE,
                                                 stdout=subprocess.PIPE) as pm:
        for line in pm.stdout:
            if line.strip() == b"READY":
                break
        else:
            raise RuntimeError("CUPTI sampler did not start")
        time.sleep(.1)
        try:
            yield
        finally:
            time.sleep(.03)
            f.write(pm.communicate(input=b"x")[0])
            if pm.returncode:
                raise RuntimeError("counter timeout or CUPTI error")


@contextmanager
def redirect(path):
    sys.stdout.flush()
    original = os.dup(1)
    try:
        with path.open("wb") as f:
            os.dup2(f.fileno(), 1)
            yield
    finally:
        os.dup2(original, 1)
        os.close(original)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--sudo-counters", action="store_true", help="sudo -n for ./counters only")
    p.add_argument("--decode-only", type=int, nargs="?", const=65, choices=(65, 500),
                   help="one token after count, with a target duration per graph in ms")
    args = p.parse_args()
    out = args.out
    out.mkdir()
    binary = Path("native/decode/libtrepannink.so")
    if not binary.exists() or not Path("counters").exists():
        p.error("launch from bench/roof/build")
    from trepannink.native import Decoder
    from bench.prefill import prompt
    from bench.sequences import cases
    from bench.token_stream import digest
    short = cases(args.model)["count"][0]
    ids = prompt()
    assert len(short) == 14
    meta = dict(diagnostic=sha256(binary.read_bytes()).hexdigest(),
                model_config=sha256((args.model/"config.json").read_bytes()).hexdigest(),
                prompts={len(x): digest(x) for x in (short, ids[:1024], ids)})
    (out/"meta.json").write_text(json.dumps(meta))
    if not args.decode_only:
        print("Calibration", flush=True)
        with (out/"bare").open("wb") as f:
            subprocess.run(["./stream"], stdout=f, check=True)
        with sampling(out/"stream.pm", args.sudo_counters), (out/"stream").open("wb") as f:
            subprocess.run(["./stream"], stdout=f, check=True)
    print("Loading release", flush=True)
    with Decoder(args.model, 2049, graph=False, packing="both", block_prefill=True,
                 release_file_cache=True, prefill_window=2048, mma_attention=True,
                 head_dtype="float32") as d:
        runs = [("control", ids[:1024]), ("14", short), ("1024", ids[:1024]), ("2048", ids)]
        if args.decode_only:
            d.reset()
            d._prefill(short)
            with sampling(out/"decode.pm", args.sudo_counters), redirect(out/"decode"):
                d.lib.roof_start(2, args.decode_only)
                token, payload, _ = d.step(11)
                if d.lib.roof_stop() != 48:
                    raise RuntimeError("incomplete decode")
            meta.update(input_id=11, probe=token, trace=sha256(payload).hexdigest(),
                        target_ms=args.decode_only)
            (out/"meta.json").write_text(json.dumps(meta))
            runs = []
        for key, seq in runs:
            print("Measuring", key, flush=True)
            d.reset()
            d._prefill(seq)
            d.reset()
            with sampling(out/(key+".pm"), args.sudo_counters), redirect(out/key):
                d.lib.roof_start(int(key == "control"), 65)
                d._prefill(seq)
                if d.lib.roof_stop() != 48:
                    raise RuntimeError("incomplete replay")
            if key != "control":
                token, payload, _ = d.step(11)
                print(key, token, sha256(payload).hexdigest(), flush=True)
    (out/"complete").touch()


if __name__ == "__main__":
    main()
