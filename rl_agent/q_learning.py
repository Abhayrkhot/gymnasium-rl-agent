"""Tabular Q-learning on the 5 x 5 grid world.

    python -m rl_agent.q_learning                      # 1,000 episodes, prints the learned path
    python -m rl_agent.q_learning --episodes 500 --seed 3 --out runs/q500.npz

The agent keeps a 25 x 4 table of action values Q(s, a), starts it at zero, and
after every step applies the Q-learning update

    Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))

where the bootstrap term is dropped when the step reached the goal
(``terminated``) but kept when the 50-step time limit cut the episode short
(``truncated``). It acts epsilon-greedily, with epsilon decaying linearly from 1
to 0.01 over the first half of the training episodes.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np

from rl_agent.gridworld import ACTION_NAMES, ENV_ID, GridWorldEnv, optimal_q_values


@dataclass
class QLearningConfig:
    alpha: float = 0.1  # learning rate
    gamma: float = 0.99  # discount
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay_fraction: float = 0.5  # epsilon decays over this share of the training episodes...
    eps_decay_episodes: int = 0  # ...or over this many episodes when > 0, whatever the budget


class QLearningAgent:
    def __init__(self, n_states: int, n_actions: int, config: QLearningConfig | None = None, seed: int = 0):
        self.config = config or QLearningConfig()
        self.q = np.zeros((n_states, n_actions))
        self.rng = np.random.default_rng(seed)

    def epsilon(self, episode: int, total_episodes: int) -> float:
        c = self.config
        decay_episodes = c.eps_decay_episodes or max(1, round(c.eps_decay_fraction * total_episodes))
        frac = min(1.0, episode / decay_episodes)
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    def act(self, state: int, epsilon: float) -> int:
        """Epsilon-greedy. Ties between equal Q-values break at random, so an all-zero row explores."""
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.q.shape[1]))
        row = self.q[state]
        return int(self.rng.choice(np.flatnonzero(row == row.max())))

    def greedy(self, state: int) -> int:
        """Deterministic greedy action (lowest index on ties), used for evaluation."""
        return int(np.argmax(self.q[state]))

    def update(self, state: int, action: int, reward: float, next_state: int, terminated: bool) -> float:
        """One Q-learning step; returns the TD error."""
        c = self.config
        target = reward if terminated else reward + c.gamma * self.q[next_state].max()
        td_error = target - self.q[state, action]
        self.q[state, action] += c.alpha * td_error
        return float(td_error)

    def save(self, path: str | Path) -> None:
        np.savez(path, q=self.q, config=json.dumps(asdict(self.config)))

    @classmethod
    def load(cls, path: str | Path) -> QLearningAgent:
        data = np.load(path)
        config = QLearningConfig(**json.loads(str(data["config"])))
        agent = cls(*data["q"].shape, config)
        agent.q = data["q"].copy()
        return agent


def greedy_episode(env: gym.Env, agent: QLearningAgent, start: tuple[int, int] | None = None) -> dict:
    """Run one greedy episode (epsilon 0) and return its steps, return, outcome and path."""
    options = {"start": start} if start is not None else None
    state, info = env.reset(options=options)
    path, total, steps, terminated, truncated = [info["position"]], 0.0, 0, False, False
    while not (terminated or truncated):
        state, reward, terminated, truncated, info = env.step(agent.greedy(state))
        total += float(reward)
        steps += 1
        path.append(info["position"])
    return {"steps": steps, "return": total, "reached_goal": bool(terminated), "path": path}


def policy_report(env: gym.Env, agent: QLearningAgent) -> dict:
    """Check the greedy policy against the true optimum, from every free cell.

    * ``optimal_actions``: cells whose greedy action is a shortest-path move (argmax of Q*).
    * ``optimal_paths``: start cells from which the greedy rollout reaches the goal in the
      fewest possible moves (breadth-first-search distance).
    """
    grid: GridWorldEnv = env.unwrapped
    q_star = optimal_q_values(grid, agent.config.gamma)
    dist = grid.shortest_distances()
    cells = [c for c in grid.free_cells() if c != grid.goal]
    optimal_actions, optimal_paths, reached = 0, 0, 0
    for cell in cells:
        s = grid.to_state(cell)
        best = np.flatnonzero(np.isclose(q_star[s], q_star[s].max(), atol=1e-9))
        optimal_actions += int(agent.greedy(s) in best)
        ep = greedy_episode(env, agent, start=cell)
        reached += int(ep["reached_goal"])
        optimal_paths += int(ep["reached_goal"] and ep["steps"] == dist[cell])
    v_err = np.abs(agent.q.max(axis=1) - q_star.max(axis=1))[[grid.to_state(c) for c in cells]]
    return {
        "cells": len(cells),
        "optimal_actions": optimal_actions,
        "optimal_paths": optimal_paths,
        "reaches_goal": reached,
        "value_error_mean": float(v_err.mean()),
        "value_error_start": float(v_err[cells.index(grid.start)]),
    }


def train(
    episodes: int,
    seed: int = 0,
    config: QLearningConfig | None = None,
    log: Callable[[str], None] | None = None,
    on_episode: Callable[[int, QLearningAgent], None] | None = None,
) -> tuple[QLearningAgent, dict]:
    """Train for ``episodes`` episodes from (0, 0).

    After every training episode the greedy policy is rolled out once from the start to
    measure how many steps it needs to reach the goal (the env is deterministic, so one
    rollout is exact; a policy that never gets there is cut off at 50 steps). Per-episode
    records come back as one list per field. ``on_episode(n, agent)`` runs after episode n.
    """
    env = gym.make(ENV_ID)
    grid: GridWorldEnv = env.unwrapped
    shortest = grid.shortest_distances()[grid.start]
    agent = QLearningAgent(env.observation_space.n, env.action_space.n, config, seed=seed)
    env.reset(seed=seed)
    fields = ("return", "steps", "reached_goal", "epsilon", "obstacle_hits", "off_grid_hits")
    history = {k: [] for k in fields}
    evals = {k: [] for k in ("steps", "return", "reached_goal")}
    train_seconds = 0.0
    for ep in range(episodes):
        t0 = time.perf_counter()
        eps = agent.epsilon(ep, episodes)
        state, _info = env.reset()
        total, steps, events = 0.0, 0, {"move": 0, "goal": 0, "obstacle": 0, "off_grid": 0}
        terminated = truncated = False
        while not (terminated or truncated):
            action = agent.act(state, eps)
            next_state, reward, terminated, truncated, info = env.step(action)
            agent.update(state, action, float(reward), next_state, terminated)
            state = next_state
            total += float(reward)
            steps += 1
            events[info["event"]] += 1
        train_seconds += time.perf_counter() - t0
        for k, v in zip(fields, (total, steps, bool(terminated), eps, events["obstacle"], events["off_grid"])):
            history[k].append(v)

        g = greedy_episode(env, agent)
        for k in evals:
            evals[k].append(g[k])
        if on_episode:
            on_episode(ep + 1, agent)  # e.g. to snapshot the Q-table; uses no randomness
        if log and (ep + 1) % max(1, episodes // 5) == 0:
            recent = history["return"][-100:]
            log(f"episode {ep + 1:>5}  eps {eps:.3f}  mean return (last {len(recent)}) "
                f"{np.mean(recent):6.2f}  greedy steps {g['steps']}")

    final = greedy_episode(env, agent)
    report = policy_report(env, agent)
    env.close()
    optimal = [r and s == shortest for r, s in zip(evals["reached_goal"], evals["steps"])]
    last_miss = max((i for i, ok in enumerate(optimal) if not ok), default=-1)
    return agent, {
        "episodes": episodes,
        "seed": seed,
        "config": asdict(agent.config),
        "shortest_path": shortest,
        "history": history,
        "evals": evals,
        "final_eval": {k: final[k] for k in ("steps", "return", "reached_goal")} | {"path": [list(p) for p in final["path"]]},
        "policy": report,
        # Episode after which the greedy path from the start was optimal at every evaluation.
        "optimal_from_episode": last_miss + 2 if last_miss + 1 < episodes else None,
        "train_seconds": train_seconds,
    }


def policy_arrows(env: gym.Env, agent: QLearningAgent) -> str:
    """The greedy policy as a text grid of arrows."""
    grid: GridWorldEnv = env.unwrapped
    arrows = "^v<>"
    rows = []
    for r in range(grid.size):
        row = []
        for c in range(grid.size):
            cell = (r, c)
            row.append("#" if cell in grid.obstacles else "G" if cell == grid.goal else arrows[agent.greedy(grid.to_state(cell))])
        rows.append(" ".join(row))
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=QLearningConfig.alpha)
    parser.add_argument("--gamma", type=float, default=QLearningConfig.gamma)
    parser.add_argument("--eps-decay-fraction", type=float, default=QLearningConfig.eps_decay_fraction)
    parser.add_argument("--out", default=None, help="save the Q-table (.npz)")
    args = parser.parse_args()

    config = QLearningConfig(alpha=args.alpha, gamma=args.gamma, eps_decay_fraction=args.eps_decay_fraction)
    agent, result = train(args.episodes, args.seed, config, log=print)
    env = gym.make(ENV_ID, render_mode="ansi")
    final, report = result["final_eval"], result["policy"]
    print(f"\ntrained {args.episodes} episodes in {result['train_seconds']:.2f} s")
    print(f"greedy run from (0, 0): {final['steps']} steps, return {final['return']:+.0f}, "
          f"{'reached the goal' if final['reached_goal'] else 'did not reach the goal'}")
    print("path: " + " -> ".join(f"({r},{c})" for r, c in final["path"]))
    print(f"greedy action is a shortest-path move in {report['optimal_actions']}/{report['cells']} cells; "
          f"shortest path from {report['optimal_paths']}/{report['cells']} start cells")
    print("\npolicy (" + ", ".join(f"{a}={n}" for a, n in zip("^v<>", ACTION_NAMES)) + ")")
    print(policy_arrows(env, agent))
    if args.out:
        agent.save(args.out)
        print(f"\nsaved Q-table to {args.out}")


if __name__ == "__main__":
    main()
