"""Learning-curve plot: training return and greedy eval return against env steps."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Categorical slots 1-3 of a CVD-validated palette (all-pairs safe for <= 3 series).
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e5e5e5", "#8a8a8a"


def _rolling(values: list[float], window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    out = np.empty_like(arr)
    for i in range(arr.size):
        lo = max(0, i + 1 - window)
        out[i] = (csum[i + 1] - csum[lo]) / (i + 1 - lo)
    return out


def plot_learning_curves(
    runs: list[dict],
    path: str | Path,
    threshold: float | None = None,
    random_mean: float | None = None,
    window: int = 20,
) -> None:
    if len(runs) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} runs per plot, got {len(runs)}")
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    panels = [
        (axes[0], f"Training episode return ({window}-episode rolling mean)"),
        (axes[1], "Greedy evaluation return (mean of eval episodes)"),
    ]
    for ax, title in panels:
        ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)
        ax.set_xlabel("environment steps")
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_2)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
        if threshold is not None:
            ax.axhline(threshold, color=REF, linestyle="--", linewidth=1)
        if random_mean is not None:
            ax.axhline(random_mean, color=REF, linestyle=":", linewidth=1)
    axes[0].set_ylabel("episode return")

    for color, run in zip(SERIES, runs):
        label = f"seed {run['seed']}"
        ep_steps = [e["step"] for e in run["episodes"]]
        axes[0].plot(ep_steps, _rolling([e["return"] for e in run["episodes"]], window),
                     color=color, linewidth=1.6, label=label)
        ev = run["evals"]
        axes[1].plot([e["step"] for e in ev], [e["mean"] for e in ev], color=color, linewidth=1.6,
                     marker="o", markersize=4, markeredgecolor="white", markeredgewidth=0.8, label=label)

    # Reference lines are labelled once, in the right margin, clear of the data.
    refs = [(threshold, f"solved\n({threshold:g})")] if threshold is not None else []
    if random_mean is not None:
        refs.append((random_mean, f"random\npolicy ({random_mean:.1f})"))
    for y, text in refs:
        axes[1].annotate(text, (1.01, y), xycoords=("axes fraction", "data"), va="center",
                         color=TEXT_2, fontsize=8.5, annotation_clip=False)
    if len(runs) > 1:
        axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.88), labelcolor=TEXT)
    fig.suptitle(f"DQN on {runs[0]['env']}", x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
