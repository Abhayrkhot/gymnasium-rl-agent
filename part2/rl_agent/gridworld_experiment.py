"""Compare Q-learning on the grid world with 500 to 5,000 training episodes.

    python -m rl_agent.gridworld_experiment                    # 6 budgets x 10 seeds, under a minute
    python -m rl_agent.gridworld_experiment --budgets 500 2000 --seeds 0 1 2

Main runs: epsilon decays over the first half of each budget, so every budget is a
complete training run (explore, then exploit). Ablation: epsilon decays over the
first 250 episodes whatever the budget, so a longer budget only adds exploitation.

Writes to ``results/gridworld/``:

* ``summary.md`` / ``summary.json``  comparison tables (mean and range over seeds)
* ``curves.npz``                     per-episode training and evaluation records of the main runs
* ``q_tables.npz``                   the learned Q-tables of the main runs
* ``rewards_per_episode.png``, ``moving_average.png``, ``eval_steps.png``, ``policies.png``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from rl_agent.gridworld import ENV_ID, GOAL, MAX_EPISODE_STEPS, OBSTACLES, START, optimal_q_values
from rl_agent.gridworld_plots import plot_eval_steps, plot_moving_average, plot_policies, plot_rewards_per_episode
from rl_agent.plot_style import _rolling
from rl_agent.q_learning import QLearningConfig, train

MA_WINDOW = 100
NEAR_OPTIMAL = 2.5  # within 0.5 of the best possible return (+3)
FIXED_DECAY_EPISODES = 250


def run_summary(result: dict) -> dict:
    """Numbers that describe one run, without the per-episode arrays."""
    returns = result["history"]["return"]
    ma = _rolling(returns, MA_WINDOW)
    reached = np.flatnonzero(ma >= NEAR_OPTIMAL)
    return {
        "seed": result["seed"],
        "final_eval": result["final_eval"],
        "policy": result["policy"],
        "optimal_from_episode": result["optimal_from_episode"],
        "ma_near_optimal_episode": int(reached[0]) + 1 if reached.size else None,
        "mean_return_last_100": float(np.mean(returns[-100:])),
        "mean_return_all": float(np.mean(returns)),
        "goal_rate_all": float(np.mean(result["history"]["reached_goal"])),
        "obstacle_hits": int(np.sum(result["history"]["obstacle_hits"])),
        "off_grid_hits": int(np.sum(result["history"]["off_grid_hits"])),
        "train_seconds": result["train_seconds"],
    }


def aggregate(runs: list[dict]) -> dict:
    def stats(values):
        """Mean and range; None entries (a run that never got there) are counted, not averaged."""
        arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
        never = len(values) - arr.size
        if arr.size == 0:
            return {"mean": None, "min": None, "max": None, "never": never}
        return {"mean": float(arr.mean()), "min": float(arr.min()), "max": float(arr.max()), "never": never}

    n_cells = runs[0]["policy"]["cells"]
    return {
        "seeds": len(runs),
        "final_steps": stats([r["final_eval"]["steps"] for r in runs]),
        "final_return": stats([r["final_eval"]["return"] for r in runs]),
        "final_reached": int(sum(r["final_eval"]["reached_goal"] for r in runs)),
        "optimal_from_episode": stats([r["optimal_from_episode"] for r in runs]),
        "ma_near_optimal_episode": stats([r["ma_near_optimal_episode"] for r in runs]),
        "mean_return_last_100": stats([r["mean_return_last_100"] for r in runs]),
        "mean_return_all": stats([r["mean_return_all"] for r in runs]),
        "optimal_actions": stats([r["policy"]["optimal_actions"] for r in runs]),
        "seeds_all_actions_optimal": int(sum(r["policy"]["optimal_actions"] == n_cells for r in runs)),
        "seeds_all_paths_optimal": int(sum(r["policy"]["optimal_paths"] == n_cells for r in runs)),
        "value_error_mean": stats([r["policy"]["value_error_mean"] for r in runs]),
        "train_seconds": stats([r["train_seconds"] for r in runs]),
        "cells": n_cells,
    }


def _fmt(s: dict, digits: int = 1, sign: bool = False) -> str:
    f = f"{{:{'+' if sign else ''}.{digits}f}}"
    if s["mean"] is None:
        return "never"
    text = f.format(s["mean"]) if s["min"] == s["max"] else f"{f.format(s['mean'])} ({f.format(s['min'])} to {f.format(s['max'])})"
    return text + (f", never in {s['never']} seeds" if s.get("never") else "")


def _fmt_g(s: dict) -> str:
    """Two significant figures, for errors that span several orders of magnitude."""
    return f"{s['mean']:.2g} ({s['min']:.2g} to {s['max']:.2g})"


def comparison_table(agg: dict[int, dict], decay_label) -> list[str]:
    budgets = list(agg)
    cells = agg[budgets[0]]["cells"]
    rows = [
        ("epsilon decays over", lambda b, a: decay_label(b)),
        ("greedy path from (0, 0) after training", lambda b, a: f"{_fmt(a['final_steps'], 0)} steps, return {_fmt(a['final_return'], 0, True)}, "
                                                            f"goal reached {a['final_reached']}/{a['seeds']}"),
        ("greedy path optimal from episode", lambda b, a: _fmt(a["optimal_from_episode"], 0)),
        (f"{MA_WINDOW}-episode moving average first >= {NEAR_OPTIMAL:g}", lambda b, a: _fmt(a["ma_near_optimal_episode"], 0)),
        ("mean training return, last 100 episodes", lambda b, a: _fmt(a["mean_return_last_100"], 2, True)),
        ("mean training return, all episodes", lambda b, a: _fmt(a["mean_return_all"], 1, True)),
        ("cells where the greedy action is a shortest-path move", lambda b, a: f"{_fmt(a['optimal_actions'], 1)} of {a['cells']}"),
        ("seeds with an optimal policy in every cell", lambda b, a: f"{a['seeds_all_actions_optimal']}/{a['seeds']}"),
        (f"mean abs error of max Q vs V* ({cells} cells)", lambda b, a: _fmt_g(a["value_error_mean"])),
        ("training time per run", lambda b, a: f"{a['train_seconds']['mean'] * 1000:.0f} ms"),
    ]
    lines = ["| | " + " | ".join(f"{b:,} episodes" for b in budgets) + " |", "|---" * (len(budgets) + 1) + "|"]
    for name, fn in rows:
        lines.append(f"| {name} | " + " | ".join(fn(b, agg[b]) for b in budgets) + " |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budgets", type=int, nargs="+", default=[500, 1000, 2000, 3000, 4000, 5000])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--out", default="results/gridworld")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = QLearningConfig()

    main_runs: dict[int, list[dict]] = {}
    ablation: dict[int, list[dict]] = {}
    curves, q_tables = {}, {}
    for budget in args.budgets:
        main_runs[budget], ablation[budget] = [], []
        for seed in args.seeds:
            agent, result = train(budget, seed, base)
            main_runs[budget].append(result)
            q_tables[f"ep{budget}_seed{seed}"] = agent.q
            for group, values in (("train", result["history"]), ("eval", result["evals"])):
                for field, v in values.items():
                    curves[f"ep{budget}/seed{seed}/{group}_{field}"] = np.asarray(v)
            _, fixed = train(budget, seed, QLearningConfig(eps_decay_episodes=FIXED_DECAY_EPISODES))
            ablation[budget].append(fixed)
        a = aggregate([run_summary(r) for r in main_runs[budget]])
        print(f"{budget:>5} episodes x {len(args.seeds)} seeds: greedy steps {_fmt(a['final_steps'], 0)}, "
              f"optimal in every cell {a['seeds_all_actions_optimal']}/{a['seeds']}, "
              f"value error {a['value_error_mean']['mean']:.3f}", flush=True)

    summaries = {b: [run_summary(r) for r in runs] for b, runs in main_runs.items()}
    agg_main = {b: aggregate(s) for b, s in summaries.items()}
    agg_fixed = {b: aggregate([run_summary(r) for r in runs]) for b, runs in ablation.items()}

    np.savez_compressed(out / "curves.npz", **curves)
    np.savez_compressed(out / "q_tables.npz", **q_tables)

    env = gym.make(ENV_ID)
    q_star = optimal_q_values(env.unwrapped, base.gamma)
    plot_rewards_per_episode(main_runs, out / "rewards_per_episode.png", window=MA_WINDOW)
    plot_moving_average(main_runs, out / "moving_average.png", window=MA_WINDOW)
    plot_eval_steps(main_runs, out / "eval_steps.png")
    # Show each budget's worst seed: fewest optimal cells, then largest value error.
    worst = {}
    for b in args.budgets:
        w = min(summaries[b], key=lambda r: (r["policy"]["optimal_actions"], -r["policy"]["value_error_mean"]))
        worst[b] = (f"worst of {len(args.seeds)} seeds (seed {w['seed']})", q_tables[f"ep{b}_seed{w['seed']}"])
    plot_policies(env.unwrapped, worst, q_star, out / "policies.png")

    n = len(args.seeds)
    lines = [
        f"Grid world {env.unwrapped.size} x {env.unwrapped.size}, start {START}, goal {GOAL}, obstacles {list(OBSTACLES)}, "
        f"episode cap {MAX_EPISODE_STEPS} steps. Q-learning alpha {base.alpha}, gamma {base.gamma}, "
        f"epsilon {base.eps_start} to {base.eps_end}. Each cell: mean over {n} seeds (range in brackets).",
        "",
        "Main runs (epsilon decays over the first half of each budget):",
        "",
        *comparison_table(agg_main, lambda b: f"episodes 1-{b // 2:,}"),
        "",
        f"Ablation (epsilon decays over the first {FIXED_DECAY_EPISODES} episodes for every budget):",
        "",
        *comparison_table(agg_fixed, lambda b: f"episodes 1-{FIXED_DECAY_EPISODES}"),
    ]
    summary = {
        "env": {"id": ENV_ID, "size": env.unwrapped.size, "start": START, "goal": GOAL, "obstacles": OBSTACLES,
                "max_episode_steps": MAX_EPISODE_STEPS, "shortest_path": main_runs[args.budgets[0]][0]["shortest_path"],
                "optimal_return": 3.0, "optimal_value_start": float(q_star.max(axis=1)[0])},
        "config": main_runs[args.budgets[0]][0]["config"],
        "seeds": args.seeds,
        "main": {str(b): {"aggregate": agg_main[b], "runs": summaries[b]} for b in args.budgets},
        "ablation_fixed_decay": {
            "eps_decay_episodes": FIXED_DECAY_EPISODES,
            **{str(b): {"aggregate": agg_fixed[b], "runs": [run_summary(r) for r in ablation[b]]} for b in args.budgets},
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
