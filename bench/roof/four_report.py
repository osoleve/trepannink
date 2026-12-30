"""Check paired four-stream PM measurements and plot the bandwidth comparison."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path
from statistics import median

from bench.roof.report import calibration

RESULTS = Path(__file__).resolve().parents[1]/"results"
ARMS = ("before.so", "four_project.so")


def points(meta, trials):
    """Return paired readings, preserving execution order within each pair."""
    steps = meta["steps"]
    if not steps or steps != sorted(set(steps)) or not trials or len(trials) % 2:
        raise ValueError("incomplete replay")
    builds = {}
    result = {arm: [] for arm in ARMS}
    for i, trial in enumerate(trials):
        arm = trial["library"]
        if arm != ARMS[(i//2+i)%2] or builds.setdefault(arm, trial["sha256"]) != trial["sha256"]:
            raise ValueError("unexpected order or build")
        times = trial["ms"]
        if (not times or not all(math.isfinite(x) and x > 0 for x in times)
                or median(times) != trial["median_ms"]):
            raise ValueError("inconsistent timing")
        if ("counter_error" in trial or not 0 < trial["max_bin_ns"] <= 3_000_000
                or min(trial["bins"], trial["read"], trial["write"]) <= 0
                or trial["read"] % 32 or trial["write"] % 32):
            raise ValueError("invalid counter window")
        count = len(steps)*len(times)
        ms = sum(times)/len(times)
        read = trial["read"]/count
        write = trial["write"]/count
        flops = 2*2304*(2304+1152)*4*8*48
        result[arm].append(dict(ms=ms, read_GBs=read/(ms*1e6), write_GBs=write/(ms*1e6),
                                GB=(read+write)/1e9, FLOP_B=flops/(read+write),
                                TFLOPs=flops/(ms*1e9)))
    if len(set(builds.values())) != 2:
        raise ValueError("expected distinct builds")
    return result


def summarize(pairs):
    summary = {}
    for arm, rows in pairs.items():
        summary[arm] = {k: median(x[k] for x in rows) for k in rows[0]}
    return summary


def plot(pairs, roof, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paper, ink, muted, rule = "#f6f4ec", "#142c25", "#52625b", "#d5d9d0"
    green, rust = "#00664f", "#ab472c"
    fig = plt.figure(figsize=(12, 6.3), facecolor=paper)
    mono, serif = "DejaVu Sans Mono", "DejaVu Serif"

    def label(x, y, text, size=11, color=ink, family=mono, **kw):
        fig.text(x, y, text, color=color, fontsize=size, family=family, **kw)

    label(.055, .91, "GLITCHLAB   /   TREPANNINK", color=green)
    label(.945, .91, "DGX SPARK   /   INKLING 2 MINI   /   C = 4", color=green, ha="right")
    label(.055, .797, "How close are the experts to the memory roof?", 24, family=serif)
    label(.055, .732, "The Last Note   /   Four simultaneous streams   /   48 layer visits per step",
          color=muted)
    ax = fig.add_axes([.098, .208, .525, .411], facecolor=paper)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, colors=muted)
    ax.set_ylabel("Read bandwidth  ·  GB/s", labelpad=10, color=muted)
    ax.set_xlabel("Paired trial", labelpad=10, color=muted)
    count = len(pairs[ARMS[0]])
    ax.set(xticks=range(1, count+1), xlim=(.6, count+.4))
    ax.yaxis.grid(color=rule, linewidth=.7)
    ax.axhline(roof, color=ink, linewidth=1.6, linestyle=(0, (4, 3)))
    ax.text(.01, roof+1.9, f"Streaming read reference   {roof:.1f} GB/s",
            transform=ax.get_yaxis_transform(), fontsize=10, color=ink)
    before, after = [[row["read_GBs"] for row in pairs[k]] for k in ARMS]
    ax.set_ylim(min(before+after)-4, max(roof, *before, *after)+8)
    for i, (a, b) in enumerate(zip(before, after), 1):
        ax.plot([i, i], [a, b], color=rule, linewidth=2)
    summary = summarize(pairs)
    label(.687, .635, f"MEDIANS OVER {count} TRIALS", color=muted)
    for arm, name, marker, color, rates, y in (
            (ARMS[1], "New schedule", "o", green, after, .555),
            (ARMS[0], "Previous schedule", "s", rust, before, .344)):
        ax.scatter(range(1, count+1), rates, c=color, s=66, marker=marker, zorder=3)
        fig.add_artist(plt.Line2D([.697], [y+.011], marker=marker, color=color, markersize=8,
                                  transform=fig.transFigure))
        label(.718, y, name, 12, color)
        label(.687, y-.078, f"{summary[arm]['read_GBs']:.1f} GB/s", 23, family=serif)
        label(.687, y-.129, f"{summary[arm]['ms']:.2f} ms across 48 visits", 11, muted)
    label(.055, .035, "GPU L2 read misses × 32 bytes. Timing includes routing, projections, activation and mixing.",
          10, muted)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, nargs="?", default=RESULTS/"four-experts.jsonl")
    p.add_argument("--plot", type=Path)
    args = p.parse_args()
    meta, *rows = map(json.loads, args.source.read_text().splitlines())
    data = points(meta, rows)
    print(json.dumps(summarize(data), indent=2))
    if args.plot:
        roof, _, _ = calibration(json.loads((RESULTS/"roof-after.json").read_bytes()))
        plot(data, roof, args.plot)
