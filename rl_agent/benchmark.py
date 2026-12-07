"""Train DQN over several seeds, compare with the random baseline, write a summary.

    python -m rl_agent.benchmark                       # CartPole-v1, seeds 0 1 2
    python -m rl_agent.benchmark --seeds 0 1 2 --out results/cartpole
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rl_agent.plots import plot_learning_curves
from rl_agent.random_agent import random_baseline
from rl_agent.train import FINAL_EVAL_SEED, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--final-eval-episodes", type=int, default=100)
    parser.add_argument("--out", default="results/cartpole")
    args = parser.parse_args()
    out = Path(args.out)

    baseline = random_baseline(args.env, args.final_eval_episodes, FINAL_EVAL_SEED)
    print(f"random policy over {baseline['episodes']} episodes: {baseline['mean']:.1f} +/- {baseline['std']:.1f}")

    runs = []
    for seed in args.seeds:
        print(f"\n=== seed {seed} ===")
        runs.append(train(env_id=args.env, total_steps=args.steps, seed=seed,
                          final_eval_episodes=args.final_eval_episodes, out_dir=out / f"seed{seed}"))

    threshold = runs[0]["reward_threshold"]
    plot_learning_curves(runs, out / "learning_curves.png", threshold=threshold, random_mean=baseline["mean"])

    rows = [
        {
            "seed": r["seed"],
            "solved_at_step": r["solved_at_step"],
            "steps": r["steps"],
            "train_seconds": r["train_seconds"],
            "steps_per_second": r["steps_per_second"],
            "final_eval": r["final_eval"],
        }
        for r in runs
    ]
    finals = [r["final_eval"]["mean"] for r in runs]
    summary = {
        "env": args.env,
        "reward_threshold": threshold,
        "final_eval_episodes": args.final_eval_episodes,
        "random_policy": baseline,
        "dqn_runs": rows,
        "dqn_mean_of_seed_means": float(np.mean(finals)),
        "seeds_solved": int(sum(m >= threshold for m in finals)) if threshold is not None else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    lines = [
        f"| policy | held-out return ({args.final_eval_episodes} episodes) | min | max | env steps | wall time |",
        "|---|---|---|---|---|---|",
        f"| random | {baseline['mean']:.1f} +/- {baseline['std']:.1f} | {baseline['min']:.0f} | {baseline['max']:.0f} | n/a | n/a |",
    ]
    for r in rows:
        f = r["final_eval"]
        lines.append(
            f"| DQN seed {r['seed']} | {f['mean']:.1f} +/- {f['std']:.1f} | {f['min']:.0f} | {f['max']:.0f} "
            f"| {r['steps']:,} | {r['train_seconds']:.0f} s |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
