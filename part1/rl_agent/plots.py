"""Learning-curve plot: training return and greedy eval return against env steps."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rl_agent.registry import ALGOS  # noqa: E402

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
    name = ALGOS.get(runs[0].get("algo", "dqn"), "DQN")
    fig.suptitle(f"{name} on {runs[0]['env']}", x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2)


def plot_comparison(
    by_algo: dict[str, list[dict]],
    path: str | Path,
    threshold: float | None = None,
    random_mean: float | None = None,
) -> None:
    """Left: greedy eval return over training, mean across seeds with the min-max range shaded.
    Right: each seed's held-out score for its best checkpoint, with the mean marked."""
    if len(by_algo) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} algorithms per plot, got {len(by_algo)}")
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2})
    fig, (ax, ax_final) = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, gridspec_kw={"width_ratios": [3, 1.25]})
    env = next(iter(by_algo.values()))[0]["env"]

    for color, (algo, runs) in zip(SERIES, by_algo.items()):
        common = set.intersection(*[{e["step"] for e in r["evals"]} for r in runs])
        steps = sorted(common)
        per_seed = np.array([[{e["step"]: e["mean"] for e in r["evals"]}[s] for s in steps] for r in runs])
        ax.fill_between(steps, per_seed.min(axis=0), per_seed.max(axis=0), color=color, alpha=0.14, linewidth=0)
        ax.plot(steps, per_seed.mean(axis=0), color=color, linewidth=1.8, label=f"{ALGOS[algo]} ({len(runs)} seeds)")

    names = list(by_algo)
    for i, (color, algo) in enumerate(zip(SERIES, names)):
        finals = [r["final_eval"]["mean"] for r in by_algo[algo]]
        ax_final.scatter([i] * len(finals), finals, s=64, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        ax_final.hlines(np.mean(finals), i - 0.28, i + 0.28, color=TEXT, linewidth=1.5, zorder=4)
        ax_final.annotate(f"{np.mean(finals):.0f}", (i + 0.3, np.mean(finals)), va="center", fontsize=9, color=TEXT)

    for a in (ax, ax_final):
        _style(a)
        if threshold is not None:
            a.axhline(threshold, color=REF, linestyle="--", linewidth=1)
        if random_mean is not None:
            a.axhline(random_mean, color=REF, linestyle=":", linewidth=1)
    refs = [(threshold, f"solved ({threshold:g})")] if threshold is not None else []
    if random_mean is not None:
        refs.append((random_mean, f"random ({random_mean:.0f})"))
    for y, text in refs:
        ax_final.annotate(text, (1.02, y), xycoords=("axes fraction", "data"), va="center",
                          color=TEXT_2, fontsize=8.5, annotation_clip=False)

    ax.set_title("Greedy evaluation return during training (mean of seeds, range shaded)", loc="left", fontsize=10.5)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("episode return")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    ax.legend(frameon=False, loc="lower right", labelcolor=TEXT)
    ax_final.set_title("Best checkpoint, 100 held-out episodes", loc="left", fontsize=10.5)
    ax_final.set_xticks(range(len(names)), [a.replace("_", "\n") for a in names])
    ax_final.set_xlim(-0.6, len(names) - 0.2)
    fig.suptitle(f"{env}: algorithm comparison", x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
