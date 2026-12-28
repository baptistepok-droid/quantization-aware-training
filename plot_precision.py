"""CIFAR-10 test accuracy across precisions for the fixed 13-epoch runs."""

import csv
from pathlib import Path
from statistics import mean

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output" / "pdf" / "cifar10_accuracy_by_precision"
MODELS = {"miniunet": "MiniUNet", "simple": "MLP (VerySimpleNet)"}
RUNS = ("fixed_13_epochs", "fixed_13_epochs_int6", "fixed_13_epochs_int4")
METHODS = ("FP32_FT", "PTQ_FT", "QAT_FT")
COLORS = ("#526A86", "#C85A1B", "#00796E")
INK = "#162437"


def means(arch, *, file_size=False):
    """Return FP32, then the PTQ/QAT pairs for 8, 6 and 4 bits, averaged over seeds."""
    baseline, values = None, []
    for run in RUNS:
        rows = []
        for seed in range(3):
            path = ROOT / "results/cifar10" / run / arch / f"seed_{seed}" / "runs.csv"
            with path.open(newline="") as file:
                data = list(csv.DictReader(file))
            if sorted(r["method"] for r in data) != sorted(METHODS) or any(
                (r["seed"], r["epoch"], r["total"]) != (str(seed), "13", "10000")
                for r in data
            ):
                raise ValueError(f"Unexpected or incomplete results in {path}")
            rows.append({r["method"]: float(r["file_kb"]) if file_size else int(r["correct"]) / 100
                         for r in data})
        fp32 = [r["FP32_FT"] for r in rows]
        if baseline is None:
            baseline = fp32
        elif baseline != fp32:
            raise ValueError(f"FP32 scores differ between precisions for {arch}")
        values.extend(mean(r[m] for r in rows) for m in METHODS[1:])
    return [mean(baseline), *values]


def plot():
    fig = Figure(figsize=(540 / 25.4, 208 / 25.4), facecolor="white")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.069, right=.987, top=.775, bottom=.197, wspace=.125)
    for ax, (arch, title) in zip(axes, MODELS.items()):
        bars = ax.bar([0, 1.48, 2.48, 3.98, 4.98, 6.48, 7.48], means(arch),
                      width=.88, color=[COLORS[0], *COLORS[1:] * 3])
        ax.set_title(title, fontsize=28, weight="bold", pad=10)
        ax.set(ylim=(0, 89), xlim=(-.71, 8.19), yticks=range(0, 81, 20))
        ax.set_xticks([0, 1.98, 4.48, 6.98], ["FP32", "INT8", "INT6", "INT4"],
                      fontsize=22, weight="bold")
        ax.tick_params(length=0, pad=12)
        ax.tick_params(axis="y", labelsize=19, colors="#485C71")
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#63768A")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D9E1E9", linewidth=1.2)
        ax.bar_label(bars, fmt="%.2f", padding=7, fontsize=19, weight="bold",
                     bbox=dict(facecolor="white", edgecolor="none", pad=.6))
    axes[0].set_ylabel("CIFAR-10 test accuracy (%)", fontsize=22, labelpad=15)
    legend = [Patch(color=c, label=m) for c, m in zip(COLORS, ["FP32 baseline", "PTQ", "QAT"])]
    fig.legend(handles=legend, loc="center", bbox_to_anchor=(.52, .938), frameon=False,
               ncol=3, fontsize=21, columnspacing=2, handlelength=1.4, handletextpad=.6)
    fig.text(.52, .045, "Mean over 3 training seeds (0, 1, 2). INT6 and INT4 use simulated quantization.",
             color="#485C71", ha="center", va="center", fontsize=18)
    return fig


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with rc_context({"pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "font.family": "DejaVu Sans"}):
        figure = plot()
        for ext in (".pdf", ".png", ".svg"):
            figure.savefig(OUTPUT.with_suffix(ext), dpi=300)
