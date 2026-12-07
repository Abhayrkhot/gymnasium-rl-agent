"""Algorithm names, per-environment presets, and checkpoint loading."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import gymnasium as gym
import torch

from rl_agent.agent import DQNAgent, DQNConfig
from rl_agent.ppo import PPOAgent, PPOConfig

ALGOS = {
    "dqn": "Double DQN",
    "dqn_plus": "Dueling Double DQN, 3-step returns",
    "ppo": "PPO, 16 vector envs",
}


@dataclass(frozen=True)
class Preset:
    config: DQNConfig | PPOConfig
    total_steps: int
    eval_every: int
    stop_at_threshold: bool  # stop at the first eval >= the env's reward_threshold


# LunarLander DQN settings. "dqn" and "dqn_plus" differ only in the two upgrades,
# so the comparison isolates them.
_LUNAR_DQN = DQNConfig(
    hidden_sizes=(256, 256),
    lr=5e-4,
    batch_size=128,
    buffer_size=100_000,
    learning_starts=10_000,
    eps_decay_steps=50_000,
)

PRESETS: dict[tuple[str, str], Preset] = {
    ("CartPole-v1", "dqn"): Preset(DQNConfig(), 100_000, 2_500, True),
    ("LunarLander-v3", "dqn"): Preset(_LUNAR_DQN, 500_000, 25_000, False),
    ("LunarLander-v3", "dqn_plus"): Preset(replace(_LUNAR_DQN, dueling=True, n_step=3), 500_000, 25_000, False),
    ("LunarLander-v3", "ppo"): Preset(PPOConfig(), 1_000_000, 25_000, False),
}


def get_preset(env_id: str, algo: str) -> Preset:
    if algo not in ALGOS:
        raise ValueError(f"unknown algo {algo!r}, choose from {sorted(ALGOS)}")
    if (env_id, algo) in PRESETS:
        return PRESETS[(env_id, algo)]
    config = {"dqn": DQNConfig(), "dqn_plus": DQNConfig(dueling=True, n_step=3), "ppo": PPOConfig()}[algo]
    return Preset(config, 200_000, 10_000, True)


def make_agent(algo: str, env: gym.Env, config, seed: int, device: str = "cpu") -> DQNAgent | PPOAgent:
    cls = PPOAgent if algo == "ppo" else DQNAgent
    return cls(env.observation_space, env.action_space, config, seed=seed, device=device)


def load_agent(path: str | Path, env: gym.Env, device: str = "cpu") -> DQNAgent | PPOAgent:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cls = PPOAgent if ckpt.get("algo") == "ppo" else DQNAgent
    return cls.load(path, env, device=device)
