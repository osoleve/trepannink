"""Reduce raw GB10 PM windows and print per-visit weighted roofline results."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

SECTOR = 32
MIB = 1 << 20
LENGTHS = (14, 1024, 2048)


def integrate(samples, start, end):
    # Each projection is bracketed by 10 ms of idleness. Include the
    # complete boundary bins and a short margin for delayed writes.
    pad = 3_000_000
    rows = [r for r in samples if start-pad <= r[0] < end+pad]
    if not rows or rows[0][0] > start or rows[-1][1] < end:
        raise ValueError("incomplete counter coverage or wrong timestamp domain")
    if any(a[1] != b[0] for a, b in zip(rows, rows[1:])):
        raise ValueError("discontinuous counter timestamps")
    widths = [b-a for a, b, *_ in rows]
    if min(widths) <= 0 or max(widths) > pad:
        raise ValueError("sampling interval exceeds margin")
    read, write = [sum(r[i] for r in rows)*SECTOR for i in (2, 3)]
    return dict(read=read, write=write, bins=len(rows), max_bin_ns=max(widths))


def windows(root, key):
    samples = None
    if key != "bare":
        samples = [list(map(int, line.split())) for line in (root/(key+".pm")).read_text().splitlines()]
    for line in (root/key).read_text().splitlines():
        if line.startswith("l2 "):
            continue
        name, num, start, end, ms, *rest = line.split()
        start, end, num, ms = int(start), int(end), int(num), float(ms)
        if abs(end-start-ms*1e6) > 1_000_000 or not (ms > 0 and num > 0):
            raise ValueError("CUDA events disagree with host timing")
        row = dict(op=name, repetitions=num, ms=ms)
        if samples is not None:
            row.update(integrate(samples, start, end))
        if rest:
            visit, layer, tokens, experts, jobs, issued = map(int, rest)
            row.update(visit=visit, layer=layer, tokens=tokens, experts=experts, jobs=jobs,
                       issued_rows=issued)
        yield row


def reduce_run(root):
    if not (root/"complete").exists():
        raise ValueError("run did not finish")
    data = json.loads((root/"meta.json").read_text())
    if (root/"decode").exists():
        data["decode"] = list(windows(root,"decode"))
        decode_pairs(data)
        return data
    data["l2"] = int((root/"bare").read_text().splitlines()[0].split()[1])
    for key in ("bare", "stream", "control", *map(str, LENGTHS)):
        rows = list(windows(root, key))
        if key in ("bare", "stream"):
            if Counter(r["op"] for r in rows) != {"read": 5, "copy": 5, "bf16": 5}:
                raise ValueError("incomplete calibration")
            if key == "stream":
                for r in rows:
                    for direction in {"read": ["read"], "copy": ["read", "write"], "bf16": []}[r["op"]]:
                        if abs(r[direction]/r["repetitions"]/(512*MIB)-1) > .02:
                            raise ValueError("calibration traffic outside 2% tolerance")
        elif key == "control":
            if Counter(r["op"] for r in rows) != {a+"-"+b: 2 for a in ("hot", "rotate")
                                                for b in ("up", "down")}:
                raise ValueError("incomplete locality control")
        else:
            validate(rows, int(key))
        data[key] = rows
    return data


def validate(rows, tokens):
    schedule = list(range(6)) + list(range(6, 18))*3 + list(range(18, 24))
    if [(r["visit"], r["op"], r["layer"]) for r in rows] != [
            (i, op, layer) for i, layer in enumerate(schedule) for op in ("up", "down")]:
        raise ValueError("missing or reordered visits")
    for a, b in zip(rows[::2], rows[1::2]):
        if a["tokens"] != tokens or a["issued_rows"] < tokens*8 or any(
                a[k] != b[k] for k in ("tokens", "experts", "jobs", "issued_rows")):
            raise ValueError("projection inputs do not match")


def calibration(data, key="bare"):
    def speed(row):
        # GB/s for stream operations, TFLOP/s for the dense BF16 GEMM.
        work = {"read": 512*MIB/1e6, "copy": 1024*MIB/1e6, "bf16": 2*4096**3/1e9}
        return work[row["op"]]*row["repetitions"]/row["ms"]
    return [median(speed(r) for r in data[key] if r["op"] == name)
            for name in ("read", "copy", "bf16")]


def aggregate(rows):
    # Sum one invocation of each visit. Do not weight cheap visits more
    # heavily just because the timer could repeat them more often.
    ms = read = write = flops = issued = minimum_weights = 0
    for r in rows:
        if r["op"] not in ("up", "down"):
            raise ValueError("expected routed projections only")
        dot = 2304*(2304 if r["op"] == "up" else 1152)
        ms += r["ms"]/r["repetitions"]
        read += r["read"]/r["repetitions"]
        write += r["write"]/r["repetitions"]
        flops += 2*dot*r["tokens"]*8
        issued += 2*dot*r["issued_rows"]
        minimum_weights += r["experts"]*dot*(9/16 if r["layer"] < 20 else 33/32)
    return dict(ms=ms, read_GB=read/1e9, write_GB=write/1e9, weight_GB=minimum_weights/1e9,
                GBs=(read+write)/ms/1e6, TFLOPs=flops/ms/1e9, FLOP_B=flops/(read+write),
                padding=issued/flops-1)


def decode_pairs(data):
    rows = data["decode"]
    if [r["op"] for r in rows] != ["decode-up", "decode-down"]*5 or any(
            r["visit"] != 48 or r["tokens"] != 1 or r["issued_rows"] != 48*8 for r in rows):
        raise ValueError("incomplete decode cycles")
    pairs = []
    for up, down in zip(rows[::2], rows[1::2]):
        ms, read, write = [sum(r[k]/r["repetitions"] for r in (up, down))
                           for k in ("ms", "read", "write")]
        pairs.append(dict(ms=ms, read_GB=read/1e9, write_GB=write/1e9,
                          GBs=(read+write)/ms/1e6))
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    run = json.loads(args.run.read_text()) if args.run.is_file() else reduce_run(args.run)
    if args.save:
        args.save.write_text(json.dumps(run, separators=(",", ":"))+"\n")
    if "decode" in run:
        pairs = decode_pairs(run)
        print("Decode medians", {k: median(r[k] for r in pairs) for k in pairs[0]})
        return
    print("GB/s read, GB/s copy, TFLOP/s dense", *calibration(run))
    for n in LENGTHS:
        rows = run[str(n)]
        validate(rows, n)
        for label, subset in [("all", rows)] + [
                (dtype+" "+op, [r for r in rows if (r["layer"] < 20) == nv and r["op"] == op])
                for dtype, nv in (("NV", True), ("MX", False)) for op in ("up", "down")]:
            print(n, label, {k: round(v, 3) for k, v in aggregate(subset).items()})


if __name__ == "__main__":
    main()
