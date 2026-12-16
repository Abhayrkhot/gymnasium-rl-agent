"""Watch the trained grid-world agent: in the terminal, or as an animated GIF.

    python -m rl_agent.gridworld_demo                         # train, then replay in the terminal
    python -m rl_agent.gridworld_demo --gif results/gridworld/greedy_agent.gif

Training runs once (1,000 episodes, seed 0 by default). The Q-table is copied after a few
chosen episodes, and for each copy the greedy agent (epsilon 0) walks from the start, so you
can see the policy go from bumping into walls to taking the 8-step shortest path. The
interactive version of this demo is the web page in ``docs/``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import gymnasium as gym

from rl_agent.gridworld import ENV_ID, GridWorldEnv
from rl_agent.q_learning import QLearningAgent, greedy_episode, train

SNAPSHOTS = (1, 15, 40)  # plus the last episode


def snapshot_agents(episodes: int, seed: int, at: tuple[int, ...]) -> tuple[dict[int, QLearningAgent], dict]:
    """Train once and keep a copy of the agent after each episode in ``at`` (and the last one)."""
    keep = sorted({e for e in at if e < episodes} | {episodes})
    copies: dict[int, QLearningAgent] = {}

    def on_episode(n: int, agent: QLearningAgent) -> None:
        if n in keep:
            copy = QLearningAgent(*agent.q.shape, agent.config)
            copy.q = agent.q.copy()
            copies[n] = copy

    _agent, result = train(episodes, seed=seed, on_episode=on_episode)
    return copies, result


def _loop_cut(path: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], bool]:
    """A deterministic greedy walk that revisits a cell loops forever: keep it up to the first repeat."""
    seen: set[tuple[int, int]] = set()
    for i, cell in enumerate(path):
        if cell in seen:
            return path[: i + 1], True
        seen.add(cell)
    return path, False


def describe(ep: dict, shortest: int) -> str:
    if ep["reached_goal"]:
        best = " (shortest possible)" if ep["steps"] == shortest else f" (shortest is {shortest})"
        return f"reaches G in {ep['steps']} steps{best}, return {ep['return']:+.0f}"
    return f"never reaches G: cut off at {ep['steps']} steps, return {ep['return']:+.0f}"


def terminal_demo(copies: dict[int, QLearningAgent], delay: float) -> None:
    env = gym.make(ENV_ID, render_mode="ansi")
    grid: GridWorldEnv = env.unwrapped
    shortest = grid.shortest_distances()[grid.start]
    clear = "\033[H\033[J" if sys.stdout.isatty() and delay > 0 else ""
    for n, agent in copies.items():
        ep = greedy_episode(env, agent)
        walk, loops = _loop_cut(ep["path"])
        for i, cell in enumerate(walk):
            print(f"{clear}After {n:,} training episode{'s' if n > 1 else ''}: greedy agent, step {i}\n")
            print(grid.grid_text(position=cell))
            if delay:
                time.sleep(delay)
        tail = " It walks in a loop, so it would repeat this forever." if loops else ""
        print(f"=> {describe(ep, shortest)}.{tail}\n")
        if delay:
            time.sleep(delay * 4)
    env.close()


def write_gif(copies: dict[int, QLearningAgent], path: Path, frame_ms: int = 280) -> int:
    """Draw each greedy walk on the grid and save the frames as a looping GIF. Returns the frame count."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import Circle, Polygon, Rectangle
    from PIL import Image

    from rl_agent.plot_style import TEXT, TEXT_2

    # Same diverging scale as the web demo: red for negative Q, gray at 0, blue for positive.
    cmap = LinearSegmentedColormap.from_list("q", ["#9d2b2c", "#efefef", "#1757ac"])
    norm = TwoSlopeNorm(vmin=-10, vcenter=0, vmax=10)
    env = gym.make(ENV_ID)
    grid: GridWorldEnv = env.unwrapped
    shortest = grid.shortest_distances()[grid.start]
    size = grid.size
    arrows = "↑↓←→"  # Up, Down, Left, Right

    def frame(n: int, agent: QLearningAgent, walk: list, i: int, caption: str) -> Image.Image:
        fig, ax = plt.subplots(figsize=(4.2, 4.9), dpi=100)
        fig.patch.set_facecolor("white")
        ax.set_xlim(0, size)
        ax.set_ylim(size, -0.02)
        ax.set_aspect("equal")
        ax.axis("off")
        for r in range(size):
            for c in range(size):
                cell = (r, c)
                if cell in grid.obstacles:
                    ax.add_patch(Rectangle((c, r), 1, 1, facecolor="#4a4a4a", edgecolor="white", hatch="//", linewidth=1.5))
                    continue
                if cell == grid.goal:
                    ax.add_patch(Rectangle((c, r), 1, 1, facecolor="#efefef", edgecolor="white", linewidth=1.5))
                    ax.text(c + 0.5, r + 0.45, "G", ha="center", va="center", fontsize=17, fontweight="bold", color=TEXT)
                    ax.text(c + 0.5, r + 0.75, "+10", ha="center", va="center", fontsize=8, color=TEXT_2)
                    continue
                q = agent.q[grid.to_state(cell)]
                corners = [(c, r), (c + 1, r), (c + 1, r + 1), (c, r + 1)]
                for a, (i0, i1) in enumerate(((0, 1), (3, 2), (0, 3), (1, 2))):  # Up, Down, Left, Right
                    tri = [corners[i0], corners[i1], (c + 0.5, r + 0.5)]
                    ax.add_patch(Polygon(tri, facecolor=cmap(norm(q[a])), edgecolor="white", linewidth=1.2))
        xs = [c + 0.5 for _r, c in walk[: i + 1]]
        ys = [r + 0.5 for r, _c in walk[: i + 1]]
        ax.plot(xs, ys, color=TEXT, linewidth=2.4, solid_capstyle="round", solid_joinstyle="round",
                path_effects=[patheffects.Stroke(linewidth=6, foreground="white"), patheffects.Normal()], zorder=3)
        for r in range(size):
            for c in range(size):
                cell = (r, c)
                if cell in grid.obstacles or cell == grid.goal:
                    continue
                ax.add_patch(Circle((c + 0.5, r + 0.5), 0.17, facecolor="white", edgecolor="none", zorder=4))
                ax.text(c + 0.5, r + 0.5, arrows[agent.greedy(grid.to_state(cell))], ha="center", va="center",
                        fontsize=11, fontweight="bold", color=TEXT, zorder=5)
        ax.text(0.08, 0.1, "S", ha="left", va="top", fontsize=10, fontweight="bold", color=TEXT, zorder=5,
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none"})
        r, c = walk[i]
        ax.add_patch(Circle((c + 0.5, r + 0.5), 0.2, facecolor=TEXT, edgecolor="white", linewidth=2.5, zorder=6))
        fig.text(0.5, 0.965, f"After {n:,} training episode{'s' if n > 1 else ''}", ha="center", va="top",
                 fontsize=12, fontweight="bold", color=TEXT)
        fig.text(0.5, 0.92, "Greedy agent (epsilon 0) walking from S", ha="center", va="top", fontsize=9, color=TEXT_2)
        fig.text(0.5, 0.045, caption, ha="center", va="bottom", fontsize=9, color=TEXT, wrap=True)
        fig.subplots_adjust(left=0.03, right=0.97, top=0.86, bottom=0.12)
        fig.canvas.draw()
        img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
        plt.close(fig)
        return img

    images, durations = [], []
    for n, agent in copies.items():
        ep = greedy_episode(env, agent)
        walk, loops = _loop_cut(ep["path"])
        for i in range(len(walk)):
            last = i == len(walk) - 1
            if not last:
                caption = f"step {i}"
            elif loops:
                caption = f"stuck in a loop: {describe(ep, shortest)}"
            else:
                caption = describe(ep, shortest)
            images.append(frame(n, agent, walk, i, caption))
            durations.append(frame_ms * 8 if last else frame_ms)
    env.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    palette = [im.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for im in images]
    palette[0].save(path, save_all=True, append_images=palette[1:], duration=durations, loop=0, optimize=True)
    return len(images)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--delay", type=float, default=0.25, help="seconds per terminal frame (0 prints without pausing)")
    p.add_argument("--gif", type=Path, help="write an animated GIF here instead of replaying in the terminal")
    args = p.parse_args()

    copies, result = snapshot_agents(args.episodes, args.seed, SNAPSHOTS)
    print(f"Trained {args.episodes:,} episodes (seed {args.seed}). The greedy path from S has been optimal "
          f"since episode {result['optimal_from_episode']}; {result['policy']['optimal_actions']} of 21 cells "
          f"have a shortest-path move; mean value error {result['policy']['value_error_mean']:.3g}.")
    if args.gif:
        frames = write_gif(copies, args.gif)
        print(f"wrote {args.gif} ({frames} frames, {args.gif.stat().st_size / 1024:.0f} KiB)")
    else:
        terminal_demo(copies, args.delay)


if __name__ == "__main__":
    main()
