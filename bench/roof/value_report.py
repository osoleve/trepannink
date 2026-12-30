"""Check value-stage experiments, then plot paired savings in milliseconds."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from math import ceil
from pathlib import Path
from statistics import median

from bench.last_note import check
from bench.report_four import read_run

ROOT = Path(__file__).resolve().parents[1]/"results"
ARMS = {"alias": "Same kernel", "unroll": "Three heads", "four": "Four stripes"}


def trials(path, fixture, profile):
    meta, *rows = map(json.loads, path.read_text().splitlines())
    variants = ["alias", "group", "stripe", "two", "four", "unroll"] if profile else list(ARMS)
    pairs, steps = (2, 20) if profile else (12, 36)
    check(meta["fixture"] == fixture and meta["profile"] == profile
          and all(meta[k] for k in ("direct_trace", "compact_decode", "partial_tiles"))
          and (meta["warm"], meta["steps"], meta["pairs"], meta["variants"]) == (5, steps, pairs, variants),
          "unexpected measurement")
    check(len(rows) == 4*pairs*len(variants), "incomplete trials")
    data = defaultdict(lambda: defaultdict(list))
    mixes = defaultdict(lambda: defaultdict(list))
    history = {}
    end = -1
    for j, row in enumerate(rows):
        block, i = divmod(j, 2)
        group, index = divmod(block, len(variants))
        label, pair = ("long", "short")[group//pairs], group%pairs
        slot = (index+pair) % len(variants)
        target = variants[slot]
        arm = ("base", target)[(i+pair+slot) % 2]
        check((row["length"], row["pair"], row["index"], row["order"], row["arm"]) ==
              (label, pair, index, i, arm), "wrong arm order")
        check(end <= row["start"] < row["end"] and row["steps"] == steps
              and 0 < row["lane_ns"] < row["wall_ns"] <= row["end"]-row["start"], "bad timing")
        end = row["end"]
        check(row.get("advance", 0) == (192 if label == "long" and not profile else 0)
              and len(row["sizes"]) == len(row["trace"]) == 4
              and all(len(bytes.fromhex(h)) == 32 for h in row["trace"]), "missing observations")
        state = (row["sizes"], row["trace"])
        check(history.setdefault(label, state) == state, "trace or history changed")
        if profile:
            slide, full, overhead = row["mix_ns"]
            check(min(slide, full, overhead) > 0 and slide+full < row["attention_ns"]
                  < row["gpu_ns"] < row["lane_ns"], "bad markers")
            mixes[label][arm].append((slide+full)/steps/1e6)
        else:
            check(row["mix_ns"] is None and row["gpu_ns"] == row["attention_ns"] == 0,
                  "unexpected profiling")
        if i:
            a, b = sorted((row, rows[j-1]), key=lambda r: r["arm"] != "base")
            for key in ("lane_ns", "wall_ns"):
                data[label, key][target].append((a[key]-b[key])/steps/1e6)
    return meta["build"], data, mixes


def interval(values):
    # The sign interval from order statistics 3 and 10 covers 96.14%
    # for 12 independent continuous draws with a common median.
    check(len(values) == 12, "need twelve pairs")
    ordered = sorted(values)
    return [round(x, 4) for x in (median(values), ordered[2], ordered[-3])]


def report():
    run, _, _ = read_run(ROOT/"four-bounded.jsonl")
    ref, _, _ = read_run(ROOT/"four-vllm.jsonl")
    fixture = run["fixture"]
    ticks = json.loads((ROOT/"four-bounded-timing.json").read_bytes())
    check(ticks["fixture"] == ref["fixture"] == fixture, "mismatched workloads")
    target = (run["seconds"]-ref["seconds"])*1000/ticks["steps_by_width"][-1]
    screen, _, mixes = trials(ROOT/"four-values-screen.jsonl", fixture, True)
    build, data, _ = trials(ROOT/"four-values-pairs.jsonl", fixture, False)
    check(build == screen, "different binaries")
    values = {k: {a: round(median(v), 4) for a, v in d.items()} for k, d in mixes.items()}
    savings = {k+"_"+metric: {a: interval(v) for a, v in arms.items()}
               for (k, metric), arms in data.items()}
    return dict(target_ms=target, mix_ms=values, saved_ms=savings), data


def plot(data, target):
    dots = [(label, name, data[label, "lane_ns"][name]) for label in ("short", "long") for name in ARMS]
    extent = max(1, ceil(max(abs(v) for _, _, values in dots for v in values)*2)/2)
    def x(value):
        return round(540+value*310/extent, 1)

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 990 488" role="img" aria-labelledby="title desc">',
           '<title id="title">Sharing the value reads cost time</title>',
           '<desc id="desc">Twelve differences per row, positive to the right. Both alternatives lost time '
           'at both lengths. The control compares identical code.</desc>',
           '<rect width="990" height="488" fill="#f4f2e9"/>',
           '<g font-family="sans-serif" fill="#17382f" font-size="16">',
           '<text x="28" y="39" font-family="serif" font-weight="bold" font-size="29">Time saved per four-token step</text>',
           '<text x="960" y="37" text-anchor="end">Glitchlab  /  Trepannink</text>',
           '<text x="28" y="69">Each dot is one pair. Bars span the 3rd to 10th values. Diamonds mark the median.</text>']
    for v in (-extent, -extent/2, 0, extent/2, extent):
        color = "#17382f" if v == 0 else "#c9d2cb"
        svg.append(f'<path stroke="{color}" d="M{x(v)} 118V430"/>')
        label = f"{v:+g}" if v else "0"
        svg.append(f'<text x="{x(v)}" y="453" text-anchor="middle">{label}</text>')
    svg += [f'<path stroke="#a14028" stroke-dasharray="5 4" d="M{x(target)} 118V430"/>',
            f'<text x="{x(target)}" y="107" fill="#a14028" text-anchor="middle">+{target:.2f} ms to catch up</text>',
            '<text x="955" y="107" text-anchor="end">Median</text>',
            '<text x="28" y="123" font-weight="bold">Short histories</text>',
            '<text x="28" y="289" font-weight="bold">Long histories</text>',
            '<text x="28" y="474" font-size="14" fill="#245a4d">All traces matched</text>']
    for j, (_, name, values) in enumerate(dots):
        y = 151+j*44+34*(j//3)
        m, a, b = interval(values)
        ink = "#245a4d" if name == "alias" else "#9b4024"
        svg.append(f'<text x="28" y="{y+6}">{ARMS[name]}</text>')
        for i, v in enumerate(values):
            svg.append(f'<circle cx="{x(v)}" cy="{y+(i%2*2-1)*(6+i//2*1.5)}" r="3" fill="{ink}" opacity=".65"/>')
        svg += [f'<path stroke="{ink}" stroke-width="3" d="M{x(a)} {y}H{x(b)}"/>',
                f'<path fill="{ink}" d="M{x(m)} {y-7}l7 7 -7 7 -7 -7Z"/>',
                f'<text x="955" y="{y+6}" text-anchor="end" font-family="monospace">{m:+.2f}</text>']
    svg += ['<text x="540" y="479" text-anchor="middle">← slower　　milliseconds　　faster →</text>', '</g></svg>']
    return "\n".join(svg)+"\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path)
    result = parser.parse_args()
    summary, raw = report()
    if result.plot:
        result.plot.write_text(plot(raw, summary["target_ms"]), encoding="utf-8")
    print(json.dumps(summary, indent=2))
