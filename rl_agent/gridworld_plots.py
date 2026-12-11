"""Figures for the grid-world Q-learning comparison (same style as ``plots.py``)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from rl_agent.gridworld import ACTION_DELTAS, MAX_EPISODE_STEPS, GridWorldEnv  # noqa: E402
from rl_agent.plots import GRID, REF, SERIES, TEXT, TEXT_2, _rolling, _style  # noqa: E402

OPTIMAL_RETURN = 3.0
CRITICAL = "#dc3c3d"  # status: wrong action (always paired with a label)
OBSTACLE = "#4a4a4a"


def _setup() -> None:
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2})


def _save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def _label(b: int) -> str:
    return f"{b:,} episodes"


def _ref(ax, y: float, text: str, style: str = "--", x: float = 1.01) -> None:
    ax.axhline(y, color=REF, linestyle=style, linewidth=1)
    ax.annotate(text, (x, y), xycoords=("axes fraction", "data"), va="center", color=TEXT_2, fontsize=8.5,
                annotation_clip=False)


def _decay_end(run: dict) -> int | None:
    eps = run["history"]["epsilon"]
    floor = run["config"]["eps_end"]
    return next((i + 1 for i, e in enumerate(eps) if e <= floor + 1e-12), None)


def plot_rewards_per_episode(runs: dict[int, list[dict]], path: str | Path, window: int = 100, seed_index: int = 0) -> None:
    """One panel per budget: every episode's total reward (thin) and its moving average (bold), one seed."""
    _setup()
    budgets = list(runs)
    fig, axes = plt.subplots(1, len(budgets), figsize=(4.1 * len(budgets), 4.0), sharey=True,
                             gridspec_kw={"width_ratios": budgets})
    axes = np.atleast_1d(axes)
    for ax, color, b in zip(axes, SERIES, budgets):
        run = runs[b][seed_index]
        returns = np.asarray(run["history"]["return"])
        x = np.arange(1, returns.size + 1)
        ax.plot(x, returns, color=color, linewidth=0.7, alpha=0.45, label="episode total reward")
        ax.plot(x, _rolling(returns, window), color=color, linewidth=2.0, label=f"{window}-episode moving average")
        _style(ax)
        ax.axhline(OPTIMAL_RETURN, color=REF, linestyle="--", linewidth=1)
        end = _decay_end(run)
        if end:
            ax.axvline(end, color=REF, linestyle=":", linewidth=1)
            ax.annotate(f"epsilon at {run['config']['eps_end']:g}\nfrom episode {end}", (end, 0.04),
                        xycoords=("data", "axes fraction"), xytext=(5, 0), textcoords="offset points",
                        fontsize=8.5, color=TEXT_2)
        ax.set_xlim(0, b)
        ax.set_title(f"{_label(b)} (seed {run['seed']})", loc="left", fontsize=10.5)
        ax.set_xlabel("training episode")
    axes[0].set_ylabel("total reward in the episode")
    axes[-1].annotate(f"optimal +{OPTIMAL_RETURN:g}", (1.01, OPTIMAL_RETURN), xycoords=("axes fraction", "data"),
                      va="center", color=TEXT_2, fontsize=8.5, annotation_clip=False)
    handles = [Line2D([], [], color=TEXT_2, linewidth=0.7, alpha=0.6, label="each episode"),
               Line2D([], [], color=TEXT_2, linewidth=2.0, label=f"{window}-episode moving average")]
    axes[-1].legend(handles=handles, frameon=False, loc="center right", labelcolor=TEXT)
    fig.suptitle("Grid world Q-learning: reward per training episode", x=0.01, ha="left", fontsize=12)
    _save(fig, path)


def plot_moving_average(runs: dict[int, list[dict]], path: str | Path, window: int = 100) -> None:
    """Moving average of episode reward for every budget, mean over seeds with the range shaded.
    Left: full range. Right: the same curves zoomed to the top of the scale."""
    _setup()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, zoom in zip(axes, (False, True)):
        for color, (b, seeds) in zip(SERIES, runs.items()):
            ma = np.array([_rolling(r["history"]["return"], window) for r in seeds])
            mean = ma.mean(axis=0)
            x = np.arange(1, ma.shape[1] + 1)
            ax.fill_between(x, ma.min(axis=0), ma.max(axis=0), color=color, alpha=0.16, linewidth=0)
            ax.plot(x, mean, color=color, linewidth=2.0, label=f"{_label(b)} ({len(seeds)} seeds)")
            if zoom:  # budget number just above the end of each curve, clear of the others
                ax.annotate(f"{b:,}", (x[-1], 3.45), ha="right", va="center", fontsize=8.5, color=TEXT)
        _style(ax)
        _ref(ax, OPTIMAL_RETURN, f"optimal +{OPTIMAL_RETURN:g}")
        ax.set_xlabel("training episode")
        ax.set_xlim(0, max(runs))
    axes[0].set_ylabel(f"{window}-episode moving average reward")
    axes[0].set_title("Full range (mean of seeds, min-max shaded)", loc="left", fontsize=10.5)
    axes[0].legend(frameon=False, loc="lower right", labelcolor=TEXT)
    axes[1].set_ylim(-6, 4)
    axes[1].set_title("Zoomed to -6 ... +4 (curves labeled by episode budget)", loc="left", fontsize=10.5)
    fig.suptitle(f"Grid world Q-learning: {window}-episode moving average of episode reward", x=0.01, ha="left", fontsize=12)
    _save(fig, path)


def plot_eval_steps(runs: dict[int, list[dict]], path: str | Path) -> None:
    """After each training episode the greedy policy is rolled out from (0, 0).
    Left: steps it needs to reach the goal (50 = cut off without reaching it), mean over seeds.
    Right: share of seeds whose greedy rollout is a shortest path. Log x covers the whole run."""
    _setup()
    shortest = next(iter(runs.values()))[0]["shortest_path"]
    fig, (ax_steps, ax_share) = plt.subplots(1, 2, figsize=(12, 4.4))
    for color, (b, seeds) in zip(SERIES, runs.items()):
        steps = np.array([r["evals"]["steps"] for r in seeds], dtype=float)
        reached = np.array([r["evals"]["reached_goal"] for r in seeds], dtype=bool)
        x = np.arange(1, steps.shape[1] + 1)
        label = f"{_label(b)} ({len(seeds)} seeds)"
        ax_steps.step(x, steps.mean(axis=0), where="post", color=color, linewidth=1.8, label=label)
        ax_share.step(x, 100 * (reached & (steps == shortest)).mean(axis=0), where="post", color=color,
                      linewidth=1.8, label=label)
    for ax in (ax_steps, ax_share):
        _style(ax)
        ax.set_xscale("log")
        ax.set_xlim(1, max(runs))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xlabel("training episode (log scale)")
    _ref(ax_steps, shortest, f"shortest\npath ({shortest})")
    _ref(ax_steps, MAX_EPISODE_STEPS, f"cut off\n({MAX_EPISODE_STEPS})", style=":")
    ax_steps.set_ylim(0, MAX_EPISODE_STEPS + 3)
    ax_steps.set_ylabel("steps to reach the goal")
    ax_steps.set_title("Greedy steps from (0, 0), mean of seeds", loc="left", fontsize=10.5)
    ax_steps.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.9), labelcolor=TEXT)
    ax_share.set_ylim(0, 105)
    ax_share.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_share.set_ylabel("seeds on the shortest path")
    ax_share.set_title(f"Share of seeds whose greedy path takes {shortest} steps", loc="left", fontsize=10.5)
    fig.suptitle("Grid world Q-learning: evaluation of the greedy policy after each training episode",
                 x=0.01, ha="left", fontsize=12)
    _save(fig, path)


def _draw_policy(ax, env: GridWorldEnv, q: np.ndarray, q_star: np.ndarray, color: str) -> tuple[int, int]:
    """Draw arrows for the greedy action and max-Q values; return (optimal cells, cells)."""
    path, cell = [env.start], env.start
    for _ in range(MAX_EPISODE_STEPS):
        nxt, _r, terminated, _e = env.transition(cell, int(np.argmax(q[env.to_state(cell)])))
        path.append(nxt)
        cell = nxt
        if terminated:
            break
    on_path = set(path)
    good = total = 0
    for r in range(env.size):
        for c in range(env.size):
            y = env.size - 1 - r  # row 0 at the top
            cell = (r, c)
            face = OBSTACLE if cell in env.obstacles else (color if cell in on_path else "white")
            ax.add_patch(Rectangle((c, y), 1, 1, facecolor=face, alpha=1.0 if cell in env.obstacles else 0.22 if cell in on_path else 1,
                                   edgecolor=GRID, linewidth=1.5))
            if cell in env.obstacles:
                continue
            if cell == env.goal:
                ax.text(c + 0.5, y + 0.5, "goal", ha="center", va="center", fontsize=9, color=TEXT, weight="bold")
                continue
            s = env.to_state(cell)
            a = int(np.argmax(q[s]))
            best = np.flatnonzero(np.isclose(q_star[s], q_star[s].max(), atol=1e-9))
            ok = a in best
            good += ok
            total += 1
            dr, dc = ACTION_DELTAS[a]
            ink = TEXT if ok else CRITICAL
            ax.annotate("", xy=(c + 0.5 + 0.28 * dc, y + 0.58 - 0.28 * dr), xytext=(c + 0.5 - 0.22 * dc, y + 0.58 + 0.22 * dr),
                        arrowprops={"arrowstyle": "-|>", "color": ink, "linewidth": 1.6, "mutation_scale": 12})
            ax.text(c + 0.5, y + 0.15, f"{q[s].max():+.2f}", ha="center", va="center", fontsize=7.5, color=TEXT_2)
            if not ok:
                ax.text(c + 0.88, y + 0.85, "!", ha="center", va="center", fontsize=10, color=CRITICAL, weight="bold")
            if cell == env.start:
                ax.text(c + 0.1, y + 0.85, "S", ha="left", va="center", fontsize=8, color=TEXT, weight="bold")
    ax.set_xlim(0, env.size)
    ax.set_ylim(0, env.size)
    ax.set_aspect("equal")
    ax.set_xticks([i + 0.5 for i in range(env.size)], range(env.size))
    ax.set_yticks([i + 0.5 for i in range(env.size)], reversed(range(env.size)))
    ax.tick_params(length=0, colors=TEXT_2, labelsize=8)
    for side in ax.spines.values():
        side.set_visible(False)
    return good, total


def plot_policies(env: GridWorldEnv, panels_in: dict[int, tuple[str, np.ndarray]], q_star: np.ndarray, path: str | Path) -> None:
    """Greedy policy and max-Q value per cell for each budget, next to the optimum.
    ``panels_in`` maps budget -> (which seed, Q-table)."""
    _setup()
    panels = [(f"{_label(b)}, {which}", q, color) for (b, (which, q)), color in zip(panels_in.items(), SERIES)]
    panels.append(("optimal (value iteration)", q_star, REF))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 4.1))
    for ax, (title, q, color) in zip(axes, panels):
        good, total = _draw_policy(ax, env, q, q_star, color)
        ax.set_title(f"{title}\nshortest-path move in {good}/{total} cells", loc="left", fontsize=10)
    legend = [
        Patch(facecolor=REF, alpha=0.3, edgecolor=GRID, label="greedy path from S"),
        Patch(facecolor=OBSTACLE, label="obstacle"),
        Line2D([], [], color=TEXT, marker=r"$\rightarrow$", linestyle="none", markersize=10, label="greedy action"),
        Line2D([], [], color=CRITICAL, marker=r"$!$", linestyle="none", markersize=8, label="not a shortest-path move"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, labelcolor=TEXT, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Learned greedy policy and max Q(s, a) per cell (row 0 at the top)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
