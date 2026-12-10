"""Figures for the report."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# A colour-blind-safe pair. Text always stays in the neutral inks.
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = {"Uncalibrated": ORANGE, "Temperature scaling": BLUE}

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titlesize": 10, "savefig.dpi": 200,
})


def _save(fig, root, name, synthetic):
    if synthetic:
        fig.text(0.5, 0.5, "SYNTHETIC TEST DATA", fontsize=24, color=MUTED, alpha=0.4, rotation=20,
                 ha="center", va="center")
    path = Path(root) / "figures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return f"figures/{name}.png"


def reliability(root, name, panels, title, synthetic=False):
    """Accuracy per confidence bin with the gap to mean confidence, over the share of samples per bin."""
    n = len(panels)
    fig, axes = plt.subplots(2, n, figsize=(2.9 * n + 0.6, 4.4), sharex=True, sharey="row", squeeze=False,
                             gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12, "wspace": 0.1})
    for i, (label, b) in enumerate(panels.items()):
        top, low = axes[:, i]
        m, used = len(b.count), b.count > 0
        x, width = (b.edges[:-1] + 0.5 / m)[used], 0.86 / m
        acc, conf, share = b.accuracy[used], b.confidence[used], b.count[used] / b.count.sum()
        gap = np.abs(conf - acc)
        top.bar(x, acc, width, color=BLUE, label="Accuracy")
        top.bar(x, gap, width, bottom=np.minimum(acc, conf), color=ORANGE, alpha=0.6, label="Gap to mean confidence")
        top.plot([0, 1], [0, 1], color=MUTED, lw=1, label="Perfect calibration")
        top.set_title(f"{label}\nECE {(share * gap).sum() * 100:.1f}%", loc="left")
        top.set(xlim=(0, 1), ylim=(0, 1), xticks=[0.2, 0.4, 0.6, 0.8])
        low.bar(x, share * 100, width, color=MUTED)
        low.set_xlabel("Confidence")
        for ax in (top, low):
            ax.grid(axis="y")
            ax.tick_params(length=0)
    axes[0, 0].set_ylabel("Accuracy")
    axes[1, 0].set_ylabel("Samples (%)")
    fig.suptitle(title, x=0.125, y=1.06, ha="left", fontsize=11, fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3 if n > 1 else 1, frameon=False)
    return _save(fig, root, name, synthetic)


def sweep(root, name, xlabel, ticks, panels, title, synthetic=False):
    """One panel per measure, so no chart needs two y-axes. Dots are means, bars are intervals."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.9 * len(panels) + 0.6, 3.2), squeeze=False,
                             gridspec_kw={"wspace": 0.2})
    for ax, (measure, series) in zip(axes[0], panels.items()):
        for i, (label, stats) in enumerate(series.items()):
            mean = np.array([s["mean"] for s in stats]) * 100
            half = np.array([0 if s["hi"] is None else s["hi"] - s["mean"] for s in stats]) * 100
            x = np.arange(len(ticks)) + (i - (len(series) - 1) / 2) * 0.12
            ax.errorbar(x, mean, [np.minimum(half, mean), half], color=SERIES[label], lw=2, marker="o", ms=8, mec="white", mew=1.5,
                        elinewidth=1.5, label=label)
        ax.set_title(measure, loc="left")
        ax.set_xticks(range(len(ticks)), ticks)
        ax.set_xlim(-0.4, len(ticks) - 0.6)
        top = ax.get_ylim()[1]
        ax.set_ylim(-0.03 * top, top * (1.3 if len(series) > 1 else 1))  # room for dots at 0 and the legend
        ax.set_xlabel(xlabel)
        ax.grid(axis="y")
        ax.tick_params(length=0)
        if len(series) > 1:
            ax.legend(frameon=False, loc="upper left", ncol=2, columnspacing=1, handletextpad=0.4)
    fig.suptitle(title, x=0.125, y=1.04, ha="left", fontsize=11, fontweight="bold")
    return _save(fig, root, name, synthetic)
