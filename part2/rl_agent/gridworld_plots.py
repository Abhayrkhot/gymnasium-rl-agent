"""Figures for the grid-world Q-learning comparison (same style as ``plots.py``).

Training budgets are ordered, and six of them are too many for one chart to tell apart by
color, so every figure is a set of small multiples: one panel per budget on shared axes,
the panel's own budget in blue and the other budgets in gray for context.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from rl_agent.gridworld import ACTION_DELTAS, MAX_EPISODE_STEPS, GridWorldEnv  # noqa: E402
from rl_agent.plot_style import GRID, REF, SERIES, TEXT, TEXT_2, _rolling, _style  # noqa: E402

OPTIMAL_RETURN = 3.0
BLUE = SERIES[0]
CONTEXT = "#c4c4c4"  # the other budgets, recessive
CRITICAL = "#dc3c3d"  # status: wrong action (always paired with a label)
OBSTACLE = "#4a4a4a"


def _setup() -> None:
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2})


def _save(fig, path, rect=(0, 0, 1, 1)) -> None:
    fig.tight_layout(rect=rect)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def _label(b: int) -> str:
    return f"{b:,} episodes"


def _grid(n: int, panel_w: float, panel_h: float, **kwargs):
    cols = min(3, n)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(panel_w * cols, panel_h * rows), squeeze=False, **kwargs)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes


def _ref_line(ax, y: float, style: str = "--") -> None:
    ax.axhline(y, color=REF, linestyle=style, linewidth=1, zorder=1)


def _ref_text(ax, y: float, text: str) -> None:
    ax.annotate(text, (1.01, y), xycoords=("axes fraction", "data"), va="center", color=TEXT_2, fontsize=8.5,
                annotation_clip=False)


def _decay_end(run: dict) -> int | None:
    eps = run["history"]["epsilon"]
    floor = run["config"]["eps_end"]
    return next((i + 1 for i, e in enumerate(eps) if e <= floor + 1e-12), None)


def plot_rewards_per_episode(runs: dict[int, list[dict]], path: str | Path, window: int = 100, seed_index: int = 0) -> None:
    """One panel per budget: every episode's total reward (thin) and its moving average (bold), one seed.
    Each panel's x-axis spans its own budget."""
    _setup()
    budgets = list(runs)
    fig, axes = _grid(len(budgets), 4.3, 3.3, sharey=True)
    for i, (ax, b) in enumerate(zip(axes.flat, budgets)):
        run = runs[b][seed_index]
        returns = np.asarray(run["history"]["return"])
        x = np.arange(1, returns.size + 1)
        ax.plot(x, returns, color=BLUE, linewidth=0.6, alpha=0.4)
        ax.plot(x, _rolling(returns, window), color=BLUE, linewidth=1.8)
        _style(ax)
        _ref_line(ax, OPTIMAL_RETURN)
        end = _decay_end(run)
        if end:
            ax.axvline(end, color=REF, linestyle=":", linewidth=1)
            ax.annotate(f"epsilon 0.01\nfrom {end:,}", (end, 0.05), xycoords=("data", "axes fraction"),
                        xytext=(4, 0), textcoords="offset points", fontsize=8, color=TEXT_2)
        ax.set_xlim(0, b)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_title(f"{_label(b)} (seed {run['seed']})", loc="left", fontsize=10.5)
        if i % axes.shape[1] == 0:
            ax.set_ylabel("total reward in the episode")
        if i >= len(budgets) - axes.shape[1]:
            ax.set_xlabel("training episode")
            ax.tick_params(labelbottom=True)  # sharex hides them on a panel with no panel below it
        if i % axes.shape[1] == axes.shape[1] - 1:
            _ref_text(ax, OPTIMAL_RETURN, f"optimal +{OPTIMAL_RETURN:g}")
    handles = [Line2D([], [], color=BLUE, linewidth=0.6, alpha=0.6, label="each episode"),
               Line2D([], [], color=BLUE, linewidth=1.8, label=f"{window}-episode moving average"),
               Line2D([], [], color=REF, linestyle="--", linewidth=1, label=f"optimal return (+{OPTIMAL_RETURN:g})")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, labelcolor=TEXT)
    fig.suptitle("Grid world Q-learning: reward per training episode", x=0.01, ha="left", fontsize=12)
    _save(fig, path, rect=(0, 0.04, 1, 1))


def plot_moving_average(runs: dict[int, list[dict]], path: str | Path, window: int = 100) -> None:
    """Moving average of episode reward, mean over seeds with the min-max range shaded.
    One panel per budget on a shared x-axis; the other budgets' means are drawn in gray."""
    _setup()
    budgets = list(runs)
    ma = {b: np.array([_rolling(r["history"]["return"], window) for r in seeds]) for b, seeds in runs.items()}
    fig, axes = _grid(len(budgets), 4.3, 3.3, sharex=True, sharey=True)
    for i, (ax, b) in enumerate(zip(axes.flat, budgets)):
        for other in budgets:
            if other != b:
                m = ma[other].mean(axis=0)
                ax.plot(np.arange(1, m.size + 1), m, color=CONTEXT, linewidth=1.0, zorder=2)
        x = np.arange(1, ma[b].shape[1] + 1)
        ax.fill_between(x, ma[b].min(axis=0), ma[b].max(axis=0), color=BLUE, alpha=0.18, linewidth=0, zorder=3)
        ax.plot(x, ma[b].mean(axis=0), color=BLUE, linewidth=2.0, zorder=4)
        _style(ax)
        _ref_line(ax, OPTIMAL_RETURN)
        ax.set_xlim(0, max(budgets))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_title(f"{_label(b)} ({len(runs[b])} seeds)", loc="left", fontsize=10.5)
        if i % axes.shape[1] == 0:
            ax.set_ylabel(f"{window}-episode moving average")
        if i >= len(budgets) - axes.shape[1]:
            ax.set_xlabel("training episode")
            ax.tick_params(labelbottom=True)  # sharex hides them on a panel with no panel below it
        if i % axes.shape[1] == axes.shape[1] - 1:
            _ref_text(ax, OPTIMAL_RETURN, f"optimal +{OPTIMAL_RETURN:g}")
    handles = [Line2D([], [], color=BLUE, linewidth=2.0, label="this budget, mean of seeds"),
               Patch(facecolor=BLUE, alpha=0.18, label="min-max over seeds"),
               Line2D([], [], color=CONTEXT, linewidth=1.0, label="the other budgets (means)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, labelcolor=TEXT)
    fig.suptitle(f"Grid world Q-learning: {window}-episode moving average of episode reward",
                 x=0.01, ha="left", fontsize=12)
    _save(fig, path, rect=(0, 0.04, 1, 1))


def plot_eval_steps(runs: dict[int, list[dict]], path: str | Path) -> None:
    """After each training episode the greedy policy is rolled out from (0, 0). One panel per budget:
    the steps it needs for every seed (thin) and their mean (bold); 50 means it never got there.
    Log x on a shared axis, so every panel covers the whole run."""
    _setup()
    budgets = list(runs)
    shortest = next(iter(runs.values()))[0]["shortest_path"]
    fig, axes = _grid(len(budgets), 4.3, 3.3, sharex=True, sharey=True)
    for i, (ax, b) in enumerate(zip(axes.flat, budgets)):
        steps = np.array([r["evals"]["steps"] for r in runs[b]], dtype=float)
        x = np.arange(1, steps.shape[1] + 1)
        for row in steps:
            ax.step(x, row, where="post", color=BLUE, linewidth=0.7, alpha=0.3)
        ax.step(x, steps.mean(axis=0), where="post", color=BLUE, linewidth=2.0)
        _style(ax)
        _ref_line(ax, shortest)
        _ref_line(ax, MAX_EPISODE_STEPS, style=":")
        last_miss = max(int(np.max(np.flatnonzero(row != shortest), initial=-1)) for row in steps) + 2
        if last_miss <= steps.shape[1]:
            note, at = f"all seeds at {shortest}\nfrom episode {last_miss}", last_miss
        else:  # some seed is still off the shortest path after the last episode
            note, at = f"{int(np.sum(steps[:, -1] == shortest))} of {len(steps)} seeds\nat {shortest} at the end", steps.shape[1]
        ax.annotate(note, (at, 0.42), xycoords=("data", "axes fraction"), xytext=(4, 0), textcoords="offset points",
                    fontsize=8, color=TEXT_2)
        ax.set_xscale("log")
        ax.set_xlim(1, max(budgets))
        ax.set_ylim(0, MAX_EPISODE_STEPS + 3)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_title(f"{_label(b)} ({len(runs[b])} seeds)", loc="left", fontsize=10.5)
        if i % axes.shape[1] == 0:
            ax.set_ylabel("steps to reach the goal")
        if i >= len(budgets) - axes.shape[1]:
            ax.set_xlabel("training episode (log scale)")
            ax.tick_params(labelbottom=True)  # sharex hides them on a panel with no panel below it
        if i % axes.shape[1] == axes.shape[1] - 1:
            _ref_text(ax, shortest, f"shortest ({shortest})")
            _ref_text(ax, MAX_EPISODE_STEPS, f"cut off ({MAX_EPISODE_STEPS})")
    handles = [Line2D([], [], color=BLUE, linewidth=0.7, alpha=0.5, label="each seed"),
               Line2D([], [], color=BLUE, linewidth=2.0, label="mean of seeds")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, labelcolor=TEXT)
    fig.suptitle("Grid world Q-learning: greedy steps from (0, 0) to the goal, evaluated after each training episode",
                 x=0.01, ha="left", fontsize=12)
    _save(fig, path, rect=(0, 0.04, 1, 1))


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
    panels = [(f"{_label(b)}, {which}", q, BLUE) for b, (which, q) in panels_in.items()]
    panels.append(("optimal (value iteration)", q_star, REF))
    cols = min(4, len(panels))
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 4.5 * rows), squeeze=False)
    for ax, (title, q, color) in zip(axes.flat, panels):
        good, total = _draw_policy(ax, env, q, q_star, color)
        ax.set_title(f"{title}\nshortest-path move in {good}/{total} cells", loc="left", fontsize=9.5)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    legend = [
        Patch(facecolor=BLUE, alpha=0.22, edgecolor=GRID, label="greedy path from S"),
        Patch(facecolor=OBSTACLE, label="obstacle"),
        Line2D([], [], color=TEXT, marker=r"$\rightarrow$", linestyle="none", markersize=10, label="greedy action"),
        Line2D([], [], color=CRITICAL, marker=r"$!$", linestyle="none", markersize=8, label="not a shortest-path move"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, labelcolor=TEXT)
    fig.suptitle("Learned greedy policy and max Q(s, a) per cell (row 0 at the top)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97), h_pad=3.0)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
