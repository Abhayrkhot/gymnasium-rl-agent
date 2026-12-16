"""Train several algorithms over several seeds, compare with the random baseline.

    python -m rl_agent.benchmark                                   # DQN on CartPole-v1, seeds 0 1 2
    python -m rl_agent.benchmark --env LunarLander-v3 --algos dqn dqn_plus ppo --jobs 9

Each run goes to ``<out>/<algo>/seed<k>/``. The summary (``summary.json``,
``summary.md``) and ``comparison.png`` go to ``<out>/``. Runs are independent
single-threaded processes, so ``--jobs`` runs them in parallel.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rl_agent.plots import plot_comparison, plot_learning_curves
from rl_agent.random_agent import random_baseline
from rl_agent.registry import ALGOS
from rl_agent.train import FINAL_EVAL_SEED, train


def _run_job(job: dict) -> dict:
    tag = f"[{job['algo']} s{job['seed']}]"
    return train(
        env_id=job["env"],
        algo=job["algo"],
        total_steps=job["steps"],
        seed=job["seed"],
        final_eval_episodes=job["final_eval_episodes"],
        out_dir=job["out_dir"],
        log=lambda msg: print(f"{tag} {msg}", flush=True),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--algos", nargs="+", default=["dqn"], choices=sorted(ALGOS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=None, help="override every preset's step budget")
    parser.add_argument("--final-eval-episodes", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=1, help="runs to train in parallel")
    parser.add_argument("--out", default=None, help="default: results/<env name>")
    args = parser.parse_args()
    out = Path(args.out or f"results/{args.env.split('-')[0].lower()}")

    baseline = random_baseline(args.env, args.final_eval_episodes, FINAL_EVAL_SEED)
    print(f"random policy over {baseline['episodes']} episodes: {baseline['mean']:.1f} +/- {baseline['std']:.1f}", flush=True)

    jobs = [
        {"env": args.env, "algo": algo, "seed": seed, "steps": args.steps,
         "final_eval_episodes": args.final_eval_episodes, "out_dir": str(out / algo / f"seed{seed}")}
        for algo in args.algos
        for seed in args.seeds
    ]
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(_run_job, jobs))
    else:
        results = [_run_job(job) for job in jobs]

    by_algo: dict[str, list[dict]] = {algo: [] for algo in args.algos}
    for run in results:
        by_algo[run["algo"]].append(run)
    threshold = results[0]["reward_threshold"]
    for algo, runs in by_algo.items():
        plot_learning_curves(runs, out / algo / "learning_curves.png", threshold=threshold, random_mean=baseline["mean"])
    plot_comparison(by_algo, out / "comparison.png", threshold=threshold, random_mean=baseline["mean"])

    summary = {
        "env": args.env,
        "reward_threshold": threshold,
        "final_eval_episodes": args.final_eval_episodes,
        "final_eval_seeds": f"{FINAL_EVAL_SEED}-{FINAL_EVAL_SEED + args.final_eval_episodes - 1}",
        "random_policy": baseline,
        "algos": {},
    }
    n = args.final_eval_episodes
    lines = [
        f"| policy | seed | held-out return ({n} episodes) | min | max | first eval >= {threshold:g} | env steps | wall time |",
        "|---|---|---|---|---|---|---|---|",
        f"| random | n/a | {baseline['mean']:.1f} +/- {baseline['std']:.1f} | {baseline['min']:.0f} | {baseline['max']:.0f} | n/a | n/a | n/a |",
    ]
    for algo, runs in by_algo.items():
        finals = [r["final_eval"]["mean"] for r in runs]
        summary["algos"][algo] = {
            "name": ALGOS[algo],
            "mean_of_seed_means": float(np.mean(finals)),
            "seeds_solved": int(sum(m >= threshold for m in finals)) if threshold is not None else None,
            "runs": [
                {k: r[k] for k in ("seed", "steps", "gradient_steps", "train_seconds", "steps_per_second",
                                   "solved_at_step", "best_step", "best_train_eval_mean", "final_eval")}
                for r in runs
            ],
        }
        for r in runs:
            f = r["final_eval"]
            solved = f"{r['solved_at_step']:,}" if r["solved_at_step"] else "never"
            lines.append(
                f"| {ALGOS[algo]} | {r['seed']} | {f['mean']:.1f} +/- {f['std']:.1f} | {f['min']:.0f} | {f['max']:.0f} "
                f"| {solved} | {r['steps']:,} | {r['train_seconds']:.0f} s |"
            )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
