"""Train a DQN or PPO agent on a Gymnasium environment.

    python -m rl_agent.train                                      # DQN on CartPole-v1
    python -m rl_agent.train --env LunarLander-v3 --algo ppo      # PPO on LunarLander
    python -m rl_agent.train --env LunarLander-v3 --algo dqn_plus --steps 300000

Algorithms: ``dqn`` (Double DQN), ``dqn_plus`` (dueling network + 3-step returns),
``ppo``. Each env/algo pair has a preset in ``rl_agent/registry.py``.

Writes ``best.pt`` (checkpoint with the best greedy eval score), ``metrics.json``
and ``learning_curve.png`` to ``--out`` (default ``runs/<env>_<algo>_seed<seed>``).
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

from rl_agent.envs import make_env, run_episodes, summarize
from rl_agent.registry import ALGOS, get_preset, load_agent, make_agent

TRAIN_EVAL_SEED = 1_000  # seeds for periodic evaluation during training
FINAL_EVAL_SEED = 10_000  # held-out seeds for the final score (shared with the random baseline)


class RunTracker:
    """Episode log, periodic greedy evaluation and best-checkpoint saving, shared by all algorithms."""

    def __init__(self, env_id, eval_episodes, threshold, stop_at_threshold, out_dir: Path, log):
        self.eval_env = make_env(env_id)
        self.env_id = env_id
        self.eval_episodes = eval_episodes
        self.threshold = threshold
        self.stop_at_threshold = stop_at_threshold
        self.out_dir = out_dir
        self.log = log
        self.episodes: list[dict] = []
        self.evals: list[dict] = []
        self.best_mean, self.best_step = -float("inf"), 0
        self.solved_at: int | None = None

    def record_episode(self, step: int, ret: float, length: int) -> None:
        self.episodes.append({"step": step, "return": ret, "length": length})

    def evaluate(self, step: int, agent, extra: str = "") -> bool:
        """Score the greedy policy, save it if it is the best so far. Returns True to stop."""
        stats = summarize(run_episodes(self.eval_env, lambda o: agent.act(o, greedy=True), self.eval_episodes, TRAIN_EVAL_SEED))
        self.evals.append({"step": step, "mean": stats["mean"], "std": stats["std"]})
        last = [e["return"] for e in self.episodes[-20:]]
        self.log(
            f"step {step:>9,}  train return (last 20) {np.mean(last) if last else float('nan'):7.1f}  "
            f"greedy eval {stats['mean']:7.1f} +/- {stats['std']:5.1f}  {extra}"
        )
        if stats["mean"] > self.best_mean:
            self.best_mean, self.best_step = stats["mean"], step
            agent.save(self.out_dir / "best.pt", env_id=self.env_id, eval_mean=self.best_mean)
        if self.threshold is not None and stats["mean"] >= self.threshold and self.solved_at is None:
            self.solved_at = step
            if self.stop_at_threshold:
                self.log(f"greedy eval reached the {self.threshold} threshold at step {step:,}, stopping")
                return True
        return False


def _train_dqn(agent, env_id: str, total_steps: int, seed: int, eval_every: int, tracker: RunTracker) -> None:
    # RecordEpisodeStatistics adds info["episode"] = {"r": return, "l": length, "t": time}
    # to the step that ends an episode.
    env = RecordEpisodeStatistics(make_env(env_id))
    recent_losses: list[float] = []
    obs, _info = env.reset(seed=seed)
    for step in range(1, total_steps + 1):
        action = agent.act(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        loss = agent.observe(obs, action, float(reward), next_obs, terminated, truncated)
        if loss is not None:
            recent_losses.append(loss)
        obs = next_obs

        if terminated or truncated:
            tracker.record_episode(step, float(info["episode"]["r"]), int(info["episode"]["l"]))
            obs, _info = env.reset()

        if step % eval_every == 0:
            loss_str = f"{np.mean(recent_losses):.4f}" if recent_losses else "nan"
            recent_losses.clear()
            if tracker.evaluate(step, agent, f"eps {agent.epsilon:.3f}  loss {loss_str}"):
                break
    env.close()


def _train_ppo(agent, env_id: str, total_steps: int, seed: int, eval_every: int, tracker: RunTracker) -> None:
    next_eval = eval_every

    def on_iteration(step: int, stats: dict) -> bool:
        nonlocal next_eval
        if step < next_eval:
            return False
        while next_eval <= step:
            next_eval += eval_every
        extra = f"kl {stats['approx_kl']:.4f}  clip {stats['clip_frac']:.3f}  loss {stats['loss']:.3f}"
        return tracker.evaluate(step, agent, extra)

    agent.learn(env_id, total_steps, seed, on_episode=tracker.record_episode, on_iteration=on_iteration)


def train(
    env_id: str = "CartPole-v1",
    algo: str = "dqn",
    total_steps: int | None = None,
    seed: int = 0,
    config=None,
    eval_every: int | None = None,
    eval_episodes: int = 20,
    final_eval_episodes: int = 100,
    out_dir: str | Path | None = None,
    stop_at_threshold: bool | None = None,
    device: str = "cpu",
    log: Callable[[str], None] = print,
) -> dict:
    preset = get_preset(env_id, algo)
    config = config or preset.config
    total_steps = total_steps or preset.total_steps
    eval_every = eval_every or preset.eval_every
    stop_at_threshold = preset.stop_at_threshold if stop_at_threshold is None else stop_at_threshold
    out_dir = Path(out_dir or f"runs/{env_id}_{algo}_seed{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)  # these MLPs are faster single-threaded, and runs can go in parallel

    probe = make_env(env_id)
    threshold = probe.spec.reward_threshold if probe.spec else None
    agent = make_agent(algo, probe, config, seed=seed, device=device)
    log(f"{env_id} / {ALGOS[algo]}: obs {probe.observation_space.shape}, actions {probe.action_space}, solved at {threshold}")
    probe.close()

    tracker = RunTracker(env_id, eval_episodes, threshold, stop_at_threshold, out_dir, log)
    start = time.perf_counter()
    (_train_ppo if algo == "ppo" else _train_dqn)(agent, env_id, total_steps, seed, eval_every, tracker)
    train_seconds = time.perf_counter() - start

    # Score the best checkpoint on held-out start states.
    best = load_agent(out_dir / "best.pt", tracker.eval_env, device=device)
    final = summarize(
        run_episodes(tracker.eval_env, lambda o: best.act(o, greedy=True), final_eval_episodes, FINAL_EVAL_SEED)
    )
    tracker.eval_env.close()
    log(
        f"best checkpoint (step {tracker.best_step:,}) over {final_eval_episodes} held-out episodes: "
        f"{final['mean']:.1f} +/- {final['std']:.1f} (min {final['min']:.0f}, max {final['max']:.0f})"
    )

    metrics = {
        "env": env_id,
        "algo": algo,
        "seed": seed,
        "config": asdict(agent.config),
        "reward_threshold": threshold,
        "steps": agent.steps,
        "gradient_steps": agent.updates,
        "train_seconds": round(train_seconds, 2),
        "steps_per_second": round(agent.steps / train_seconds, 1),
        "solved_at_step": tracker.solved_at,
        "best_step": tracker.best_step,
        "best_train_eval_mean": tracker.best_mean,
        "final_eval": final,
        "episodes": tracker.episodes,
        "evals": tracker.evals,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    from rl_agent.plots import plot_learning_curves

    plot_learning_curves([metrics], out_dir / "learning_curve.png", threshold=threshold)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--algo", default="dqn", choices=sorted(ALGOS))
    parser.add_argument("--steps", type=int, default=None, help="max environment steps (default: preset)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=None, help="default: preset")
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--final-eval-episodes", type=int, default=100)
    parser.add_argument("--out", default=None)
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--stop", dest="stop", action="store_true", default=None, help="stop once eval reaches the threshold")
    stop.add_argument("--no-stop", dest="stop", action="store_false", help="always use the full step budget")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    train(
        env_id=args.env,
        algo=args.algo,
        total_steps=args.steps,
        seed=args.seed,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        final_eval_episodes=args.final_eval_episodes,
        out_dir=args.out,
        stop_at_threshold=args.stop,
        device=args.device,
    )


if __name__ == "__main__":
    main()
