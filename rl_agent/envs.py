"""Environment helpers shared by training, evaluation and the random baseline."""

from __future__ import annotations

from collections.abc import Callable

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import FlattenObservation


def make_env(env_id: str, render_mode: str | None = None) -> gym.Env:
    """``gym.make`` plus FlattenObservation when the observation is a multi-dim Box.

    ``gym.make`` already wraps the env in TimeLimit, OrderEnforcing and
    PassiveEnvChecker, so episodes are capped (CartPole-v1 at 500 steps).
    """
    env = gym.make(env_id, render_mode=render_mode)
    space = env.observation_space
    if isinstance(space, gym.spaces.Box) and len(space.shape) != 1:
        env = FlattenObservation(env)
    return env


def run_episodes(
    env: gym.Env,
    policy: Callable[[np.ndarray], int],
    n_episodes: int,
    seed: int,
) -> list[float]:
    """Run ``n_episodes`` with ``policy`` and return each episode's total reward.

    Episode i resets with seed ``seed + i`` so results are reproducible and every
    policy is scored on the same set of start states.
    """
    returns = []
    for i in range(n_episodes):
        obs, _info = env.reset(seed=seed + i)
        total, episode_over = 0.0, False
        while not episode_over:
            obs, reward, terminated, truncated, _info = env.step(policy(obs))
            total += float(reward)
            episode_over = terminated or truncated
        returns.append(total)
    return returns


def summarize(returns: list[float]) -> dict[str, float]:
    arr = np.asarray(returns, dtype=np.float64)
    return {
        "episodes": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }
