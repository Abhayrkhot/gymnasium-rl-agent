"""Train a DQN agent on a Gymnasium environment.

    python -m rl_agent.train                              # CartPole-v1, seed 0
    python -m rl_agent.train --env Acrobot-v1 --steps 150000
    python -m rl_agent.train --no-stop                    # use the full step budget

Writes ``best.pt`` (checkpoint with the best greedy eval score), ``metrics.json``
and ``learning_curve.png`` to ``--out`` (default ``runs/<env>_seed<seed>``).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from gymnasium.wrappers import RecordEpisodeStatistics

from rl_agent.agent import DQNAgent, DQNConfig
from rl_agent.envs import make_env, run_episodes, summarize

TRAIN_EVAL_SEED = 1_000  # seeds for periodic evaluation during training
FINAL_EVAL_SEED = 10_000  # held-out seeds for the final score (shared with the random baseline)


def train(
    env_id: str = "CartPole-v1",
    total_steps: int = 100_000,
    seed: int = 0,
    config: DQNConfig | None = None,
    eval_every: int = 2_500,
    eval_episodes: int = 20,
    final_eval_episodes: int = 100,
    out_dir: str | Path | None = None,
    stop_at_threshold: bool = True,
    device: str = "cpu",
    log: Callable[[str], None] = print,
) -> dict:
    out_dir = Path(out_dir or f"runs/{env_id}_seed{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)  # a 2x128 MLP is faster single-threaded

    # RecordEpisodeStatistics adds info["episode"] = {"r": return, "l": length, "t": time}
    # to the step that ends an episode.
    env = RecordEpisodeStatistics(make_env(env_id))
    eval_env = make_env(env_id)
    threshold = env.spec.reward_threshold if env.spec else None

    agent = DQNAgent(env.observation_space, env.action_space, config, seed=seed, device=device)
    log(f"{env_id}: obs {env.observation_space}, actions {env.action_space}, solved at {threshold}")

    episodes: list[dict] = []
    evals: list[dict] = []
    best_mean, best_step = -float("inf"), 0
    recent_losses: list[float] = []
    solved_at = None
    start = time.perf_counter()

    obs, _info = env.reset(seed=seed)
    for step in range(1, total_steps + 1):
        action = agent.act(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        loss = agent.observe(obs, action, float(reward), next_obs, terminated)
        if loss is not None:
            recent_losses.append(loss)
        obs = next_obs

        if terminated or truncated:
            ep = info["episode"]
            episodes.append({"step": step, "return": float(ep["r"]), "length": int(ep["l"])})
            obs, _info = env.reset()

        if step % eval_every == 0:
            stats = summarize(run_episodes(eval_env, lambda o: agent.act(o, greedy=True), eval_episodes, TRAIN_EVAL_SEED))
            last = [e["return"] for e in episodes[-20:]]
            evals.append({"step": step, "mean": stats["mean"], "std": stats["std"]})
            log(
                f"step {step:>7,}  eps {agent.epsilon:.3f}  "
                f"train return (last 20) {np.mean(last) if last else float('nan'):6.1f}  "
                f"greedy eval {stats['mean']:6.1f} +/- {stats['std']:5.1f}  "
                f"loss {np.mean(recent_losses) if recent_losses else float('nan'):.4f}"
            )
            recent_losses.clear()
            if stats["mean"] > best_mean:
                best_mean, best_step = stats["mean"], step
                agent.save(out_dir / "best.pt", env_id=env_id, eval_mean=best_mean)
            if threshold is not None and stats["mean"] >= threshold and solved_at is None:
                solved_at = step
                if stop_at_threshold:
                    log(f"greedy eval reached the {threshold} threshold at step {step:,}, stopping")
                    break

    train_seconds = time.perf_counter() - start
    steps_done = agent.steps
    env.close()

    # Score the best checkpoint on held-out start states.
    best = DQNAgent.load(out_dir / "best.pt", eval_env, device=device)
    final = summarize(
        run_episodes(eval_env, lambda o: best.act(o, greedy=True), final_eval_episodes, FINAL_EVAL_SEED)
    )
    eval_env.close()
    log(
        f"best checkpoint (step {best_step:,}) over {final_eval_episodes} held-out episodes: "
        f"{final['mean']:.1f} +/- {final['std']:.1f} (min {final['min']:.0f}, max {final['max']:.0f})"
    )

    metrics = {
        "env": env_id,
        "seed": seed,
        "config": asdict(agent.config),
        "reward_threshold": threshold,
        "steps": steps_done,
        "gradient_steps": agent.updates,
        "train_seconds": round(train_seconds, 2),
        "steps_per_second": round(steps_done / train_seconds, 1),
        "solved_at_step": solved_at,
        "best_step": best_step,
        "best_train_eval_mean": best_mean,
        "final_eval": final,
        "episodes": episodes,
        "evals": evals,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    from rl_agent.plots import plot_learning_curves

    plot_learning_curves([metrics], out_dir / "learning_curve.png", threshold=threshold)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--steps", type=int, default=100_000, help="max environment steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=2_500)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--final-eval-episodes", type=int, default=100)
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-stop", action="store_true", help="keep training after the threshold is reached")
    parser.add_argument("--device", default="cpu")
    defaults = DQNConfig()
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--gamma", type=float, default=defaults.gamma)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--eps-decay-steps", type=int, default=defaults.eps_decay_steps)
    parser.add_argument("--hidden", type=int, nargs="+", default=list(defaults.hidden_sizes))
    args = parser.parse_args()

    config = DQNConfig(
        lr=args.lr,
        gamma=args.gamma,
        batch_size=args.batch_size,
        eps_decay_steps=args.eps_decay_steps,
        hidden_sizes=tuple(args.hidden),
    )
    train(
        env_id=args.env,
        total_steps=args.steps,
        seed=args.seed,
        config=config,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        final_eval_episodes=args.final_eval_episodes,
        out_dir=args.out,
        stop_at_threshold=not args.no_stop,
        device=args.device,
    )


if __name__ == "__main__":
    main()
