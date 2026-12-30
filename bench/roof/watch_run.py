"""Run a benchmark alongside a 1 Hz GB10 and Linux pressure log.

Usage: python -m bench.roof.watch_run private.jsonl -- python bench/...
Counters in /proc are system-wide. Keep the raw log on the measurement host.
"""
from argparse import ArgumentParser, REMAINDER
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from time import monotonic_ns

FIELDS = ("temperature.gpu", "clocks.current.sm", "clocks.current.memory", "utilization.gpu",
          "utilization.memory", "power.draw", "clocks_event_reasons.sw_thermal_slowdown",
          "clocks_event_reasons.hw_thermal_slowdown", "clocks_event_reasons.sw_power_cap")


def number(value):
    if value == "Active":
        return 1
    if value == "Not Active":
        return 0
    try:
        return float(value)
    except ValueError:
        return None


def sample(line):
    v = list(map(number, line.strip().split(", ")))
    result = dict(t=monotonic_ns(), **dict(zip(FIELDS, v, strict=True)))
    for path, keys in (("/proc/meminfo", {"MemAvailable", "Dirty", "Writeback"}),
                       ("/proc/vmstat", {"pswpin", "pswpout", "pgmajfault"})):
        for row in Path(path).read_text().splitlines():
            name, value, *_ = row.split()
            name = name.rstrip(":")
            if name in keys:
                result[name] = int(value)
    for kind in ("memory", "io"):
        path = Path("/proc/pressure")/kind
        if path.exists():
            for row in path.read_text().splitlines():
                result[kind+"_"+row.split()[0]] = int(row.split("total=")[1])
    cpu = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    result.update(cpu_ticks=sum(cpu), idle_ticks=cpu[3]+cpu[4])
    return result


def watch(path, cmd):
    os.umask(0o077)
    monitor = ["stdbuf", "-oL", "nvidia-smi", "--query-gpu="+",".join(FIELDS),
               "--format=csv,noheader,nounits", "-l", "1"]
    with path.open("x") as log, subprocess.Popen(monitor, stdout=subprocess.PIPE, text=True) as smi:
        try:
            print(json.dumps(sample(smi.stdout.readline())), file=log, flush=True)
            with subprocess.Popen(cmd) as child:
                for line in smi.stdout:
                    print(json.dumps(sample(line)), file=log, flush=True)
                    if child.poll() is not None:
                        return child.returncode
                raise RuntimeError("telemetry stopped before the benchmark")
        finally:
            smi.terminate()


def summarize(samples, start, end):
    """Keep wall-clock spans separate from the cold model load."""
    series = [r for r in samples if start <= r["t"] <= end]
    stamps = [r["t"] for r in series]
    if len(stamps) < 2 or any(a >= b for a, b in zip(stamps, stamps[1:])):
        raise ValueError("need ordered telemetry across the trial")
    result = dict(samples=len(series), span_s=(end-start)/1e9,
                  max_gap_s=max(b-a for a, b in zip([start]+stamps, stamps+[end]))/1e9)
    for k in FIELDS + ("MemAvailable", "Dirty", "Writeback"):
        values = [r[k] for r in series if r.get(k) is not None]
        result[k] = [min(values), median(values), max(values)] if values else None
    for k in ("pswpin", "pswpout", "pgmajfault", "memory_some", "memory_full", "io_some", "io_full"):
        if k in series[0] and k in series[-1]:
            result[k] = series[-1][k] - series[0][k]
    return result


def health(path, source):
    samples = list(map(json.loads, path.read_text().splitlines()))
    if source.suffix == ".jsonl":
        rows = list(map(json.loads, source.read_text().splitlines()[1:]))
        return {case: summarize(samples, min(r["start"] for r in rows if r["length"] == case),
                                max(r["end"] for r in rows if r["length"] == case))
                for case in sorted({r["length"] for r in rows})}
    # The fixed experiment begins with four three-token warm-ups. Keep
    # them here so the health interval spans all of the worker's ticks.
    ticks = json.loads(source.read_bytes())
    return {"worker": summarize(samples, ticks[0][-2], ticks[-1][-1])}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, help="trial JSONL or private worker ticks.json")
    parser.add_argument("path", type=Path)
    parser.add_argument("cmd", nargs=REMAINDER)
    args = parser.parse_args()
    if args.summary:
        print(json.dumps(health(args.path, args.summary), indent=2))
    else:
        if not args.cmd:
            parser.error("expected a command")
        raise SystemExit(watch(args.path, args.cmd))
