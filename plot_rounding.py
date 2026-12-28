"""Illustrate the training rule in ablation.py without loading CIFAR-10."""

import torch
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ablation import smooth_round
from plot_precision import COLORS, INK, OUTPUT


if __name__ == "__main__":
    _, hard, soft = COLORS
    u = torch.linspace(-2, 2, 2001, dtype=torch.float64, requires_grad=True)
    y = smooth_round(u)
    grad, = torch.autograd.grad(y.sum(), u)
    x = u.detach().numpy()
    with rc_context({"pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
                     "font.size": 19, "font.family": "DejaVu Sans"}):
        fig = Figure(figsize=(19, 7.4))
        left, right = fig.subplots(1, 2)
        fig.subplots_adjust(left=.07, right=.985, bottom=.205, top=.775, wspace=.21)
        left.step(range(-2, 3), range(-2, 3), where="mid", color=hard, lw=3, ls="--")
        left.plot(x, y.detach().numpy(), color=soft, lw=3.6)
        right.axhline(1, color=hard, lw=3, ls="--")
        right.plot(x, grad.numpy(), color=soft, lw=3.6)
        left.set(ylim=(-2.2, 2.2), yticks=range(-2, 3), ylabel="Output in quantization steps")
        right.set(ylim=(-.14, 4.25), yticks=range(5), ylabel="Gradient passed backward")
        for ax, title in zip((left, right), ("Forward pass", "Backward pass")):
            ax.set_title(title, fontsize=24, weight="bold", pad=12)
            ax.set(xlim=(-2, 2), xticks=range(-2, 3), xlabel="Input in quantization steps")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6, colors="#485C71")
            ax.set_axisbelow(True)
            ax.grid(color="#D9E1E9")
        fig.legend(handles=[Line2D([], [], color=hard, lw=3, ls="--", label="Hard rounding + STE"),
                            Line2D([], [], color=soft, lw=3.6, label="Smooth rounding")],
                   loc="upper center", ncol=2, frameon=False, fontsize=21)
        fig.text(.53, .036, "Training within the quantization range. Both methods use hard rounding for validation and testing.",
                 ha="center", color="#485C71", fontsize=17)
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(OUTPUT.with_name(f"rounding_ablation.{ext}"), dpi=300)
