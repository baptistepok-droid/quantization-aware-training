"""Plot mean test accuracy against serialized checkpoint size for both architectures."""

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from plot_precision import COLORS, INK, OUTPUT, means

TARGET = OUTPUT.with_name("cifar10_accuracy_vs_size")
MARKERS = {"miniunet": "o", "simple": "s"}
NAMES = {"miniunet": "U-Net", "simple": "MLP"}
MARKER_SIZE = 15
FP, PTQ, QAT = COLORS


def plot():
    fig = Figure(figsize=(540 / 25.4, 225 / 25.4), facecolor="white")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.07, right=.986, bottom=.26, top=.79, wspace=.135)
    axes[0].set_ylabel("CIFAR-10 test accuracy (%)", fontsize=22, labelpad=15)
    fig.text(.53, .108, "Serialized model size (kB, log scale)", fontsize=21, ha="center")

    def point(ax, x, y, marker, color, side, dx=0):
        ax.plot(x, y, marker=marker, ms=MARKER_SIZE, mec=color, mew=2.2,
                mfc="none" if color == PTQ else color, zorder=4 if color == PTQ else 3)
        ax.annotate(f"{y:.2f}", (x, y), xytext=(dx, 23 * side), textcoords="offset points",
                    ha="center", va="center", fontsize=19, weight="bold",
                    color="#B64B12" if color == PTQ else color,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=5)

    for ax, (arch, marker) in zip(axes, MARKERS.items()):
        kb, acc = means(arch, file_size=True), means(arch)
        if kb[1::2] != kb[2::2]:
            raise ValueError(f"PTQ and QAT file sizes differ for {arch}")
        ax.set_title(NAMES[arch], fontsize=27, weight="bold", pad=13)
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        xs = [kb[i] for i in (5, 3, 1, 0)]
        ax.set_xlim(xs[0] / 1.23, xs[-1] * 1.23)
        if arch == "miniunet":
            ax.set(ylim=(56, 81), yticks=range(60, 81, 5))
        else:
            ax.set(ylim=(40, 56), yticks=range(40, 57, 4))
        ax.set_xticks(xs, [f"{s}\n{x:,.0f}" for s, x in zip(("INT4", "INT6", "INT8", "FP32"), xs)],
                      linespacing=1.3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D9E1E9", linewidth=1.15)
        ax.grid(axis="x", color="#E5EBF0", linewidth=1, linestyle=(0, (3, 5)))
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#63768A")
        ax.tick_params(length=0, pad=10, labelsize=19, colors="#485C71")
        for indices, color, style in [([6, 4, 2, 0], QAT, "-"), ([5, 3, 1, 0], PTQ, (0, (5, 5)))]:
            ax.plot([kb[k] for k in indices], [acc[k] for k in indices],
                    lw=2.3, color=color, linestyle=style, zorder=2,
                    marker=marker, ms=MARKER_SIZE, mfc="white", mew=0)
        point(ax, kb[0], acc[0], marker, FP, 1)
        for i in (1, 3, 5):
            x, p, q = kb[i], acc[i], acc[i+1]
            sign = 1 if p >= q else -1
            point(ax, x, p, marker, PTQ, sign, dx=15 if i == 3 else 0)
            point(ax, x, q, marker, QAT, -sign, dx=-17 if i == 5 else 0)

    keys = [Line2D([], [], color=FP, lw=7, label="FP32 baseline"),
            Line2D([], [], color=PTQ, lw=3, ls="--", label="PTQ"),
            Line2D([], [], color=QAT, lw=3, label="QAT")]
    fig.legend(handles=keys, loc="center", bbox_to_anchor=(.52, .95), ncol=3, frameon=False,
               fontsize=20, columnspacing=1.6, handlelength=2, handletextpad=.6)
    fig.text(.53, .036, "Mean over 3 training seeds (0, 1, 2). INT6 and INT4 use simulated quantization.",
             ha="center", va="center", fontsize=18, color="#485C71")
    return fig


if __name__ == "__main__":
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with rc_context({"pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
                     "font.family": "DejaVu Sans"}):
        figure = plot()
        for ext in (".pdf", ".png", ".svg"):
            figure.savefig(TARGET.with_suffix(ext), dpi=300)
