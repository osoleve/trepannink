"""Plot the empirical roofline. Optional dependency: matplotlib."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

from bench.roof.report import LENGTHS, aggregate, calibration, decode_pairs, validate


def decode_point(data):
    # Keep time, bytes and throughput from the same median-rate trial.
    pair = sorted(decode_pairs(data), key=lambda r: r["GBs"])[2]
    flops = 2*2304*(2304+1152)*8*48
    return dict(pair, TFLOPs=flops/pair["ms"]/1e9,
                FLOP_B=flops/(pair["read_GB"]+pair["write_GB"])/1e9)


def figure(previous, current, decode=None):
    paper, ink, grey, rule = "#f6f4ec", "#142c25", "#52625b", "#d5d9d0"
    green, orange = "#00664f", "#ab472c"
    plt.rcParams.update({"text.color": ink, "font.family": "DejaVu Sans", "font.size": 11,
                         "axes.labelcolor": grey, "axes.edgecolor": rule,
                         "xtick.color": grey, "ytick.color": grey})
    fig = plt.figure(figsize=(13, 7), facecolor=paper)
    for x, side, text in [(.055, "left", "GLITCHLAB     /     TREPANNINK"),
                          (.945, "right", "DGX SPARK     /     GB10      ·      INKLING 2 MINI")]:
        fig.text(x, .92, text, ha=side, family="DejaVu Sans Mono", color=green, fontsize=12)
    fig.text(.055, .825, "How close do the experts get to the roof?", size=27, family="DejaVu Serif")
    read, copy, dense = calibration(current)
    ax = fig.add_axes([.08, .22, .52, .51], facecolor=paper)
    ridge = dense*1000/read
    low = 2 if decode else 8
    ax.set(xscale="log", yscale="log", xlim=(low, 1024), ylim=(low/8, 128))
    for axis, scale in [(ax.xaxis, 1), (ax.yaxis, 1/8)]:
        axis.set_major_locator(FixedLocator([2**i*scale for i in range(1, 11) if 2**i >= low]))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(lambda x, _: f"{x:g}")
    ax.grid(color=rule, linewidth=.7, zorder=0)
    ax.tick_params(length=0, pad=9)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Useful FLOPs per byte of GPU traffic", labelpad=11)
    ax.set_ylabel("Useful TFLOP/s", labelpad=9)
    ax.plot([low, ridge, 1024], [low*read/1000, dense, dense], color=ink, lw=2.5, zorder=2)
    ax.plot([low, dense*1000/copy], [low*copy/1000, dense], color=grey,
            linestyle=(0, (4, 3)), lw=1, zorder=1)
    ax.annotate(f"{dense:.1f} TFLOP/s  ·  dense BF16", (ridge, dense),
                xytext=(-12, 0), textcoords="offset points", ha="right", va="center")
    ax.annotate(f"{read:.0f} GB/s  ·  read", (42, .042*read), rotation=28, color=ink,
                xytext=(-7, 1), textcoords="offset points", ha="center")
    fig.text(.655, .705, "Projection time", size=18, family="DejaVu Serif")
    fig.text(.655, .664, "Sum across 48 layer visits", size=11, color=grey)
    points = []
    if decode:
        if any(decode[0].get(k) != decode[1].get(k)
               for k in ("trace", "prompts", "input_id", "target_ms", "model_config")):
            raise ValueError("mismatched decode output")
        points.append(("Decode", "Decode", *map(decode_point, decode)))
    for n in LENGTHS:
        key = str(n)
        if previous["prompts"][key] != current["prompts"][key]:
            raise ValueError("mismatched prompt")
        for run in (previous, current):
            validate(run[key], n)
        points.append((f"{n:,}", f"{n:,} tokens", aggregate(previous[key]), aggregate(current[key])))
    for i, (label, title, old, new) in enumerate(points):
        ax.plot([old["FLOP_B"], new["FLOP_B"]], [old["TFLOPs"], new["TFLOPs"]],
                lw=1.4, color=grey, zorder=3)
        for row, color, fill in [(old, orange, paper), (new, green, green)]:
            ax.scatter(row["FLOP_B"], row["TFLOPs"], s=65, linewidth=1.8,
                       edgecolor=color, facecolor=fill, zorder=4)
        left = label=="1,024"
        ax.annotate(label, (new["FLOP_B"], new["TFLOPs"]),
                    xytext=(-11,-10) if left else (12,-3), textcoords="offset points",
                    ha="right" if left else "left", va="center", color=green, weight="bold")
        y = .585-i*.44/len(points)
        fig.text(.655, y, title, weight="bold")
        fig.text(.943, y, f"{old['ms']:.1f} → {new['ms']:.1f} ms", ha="right")
        fig.text(.655, y-.045, f"{new['GBs']:.1f} GB/s   ·   {new['TFLOPs']:.1f} TFLOP/s",
                 color=green, family="DejaVu Sans Mono")
        fig.add_artist(plt.Line2D([.655,.945], [y-.071]*2, color=rule, lw=1))
    fig.text(.065, .06, "○  Before", color=orange, weight="bold")
    fig.text(.17, .06, "●  After", color=green, weight="bold")
    fig.text(.272, .06, f"Dashed line  ·  {copy:.0f} GB/s copy      |      Traffic from L2 read misses and writes. Isolated projections only.",
             color=grey, size=10)
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--decode", nargs=2, type=Path, metavar=("OLD", "NEW"))
    args = p.parse_args()
    records = [json.loads(f.read_text()) for f in args.decode] if args.decode else None
    figure(json.loads(args.before.read_text()), json.loads(args.after.read_text()), records).savefig(
        args.output, dpi=150)
