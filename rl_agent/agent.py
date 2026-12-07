"""Deep Q-Network (DQN) agent for Gymnasium environments.

The agent works with any environment whose observation space is a 1-D ``Box``
and whose action space is ``Discrete`` (CartPole-v1, Acrobot-v1, MountainCar-v0,
LunarLander-v3, ...). It replaces the ``env.action_space.sample()`` call from the
Gymnasium "Basic Usage" loop with a learned epsilon-greedy policy.

Pieces:
* ``QNetwork``: an MLP that maps an observation to one Q-value per action.
* ``ReplayBuffer``: a fixed-size ring buffer of past transitions.
* ``DQNAgent``: epsilon-greedy acting, Double DQN targets, Huber loss and a
  soft-updated target network.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DQNConfig:
    """Hyperparameters. The defaults solve CartPole-v1 in well under 100k steps."""

    gamma: float = 0.99  # discount factor for future rewards
    lr: float = 5e-4  # Adam learning rate
    batch_size: int = 128
    buffer_size: int = 50_000  # replay buffer capacity (transitions)
    learning_starts: int = 1_000  # env steps of pure exploration before the first update
    train_freq: int = 1  # run an update every `train_freq` env steps
    gradient_steps: int = 1  # gradient steps per update
    tau: float = 0.005  # soft target update rate: target <- tau * online + (1 - tau) * target
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 20_000  # linear decay of epsilon over this many env steps
    hidden_sizes: tuple[int, ...] = (128, 128)
    max_grad_norm: float = 10.0
    double_dqn: bool = True


class QNetwork(nn.Module):
    """MLP that outputs Q(s, a) for every action a."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes: tuple[int, ...]):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for size in hidden_sizes:
            layers += [nn.Linear(in_dim, size), nn.ReLU()]
            in_dim = size
        layers.append(nn.Linear(in_dim, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class ReplayBuffer:
    """Fixed-size ring buffer of (obs, action, reward, next_obs, terminated)."""

    def __init__(self, capacity: int, obs_dim: int, rng: np.random.Generator):
        self.capacity = capacity
        self.rng = rng
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(self, obs, action: int, reward: float, next_obs, terminated: bool) -> None:
        i = self.pos
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.terminated[i] = float(terminated)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "terminated": self.terminated[idx],
        }


def _check_spaces(observation_space: gym.Space, action_space: gym.Space) -> tuple[int, int]:
    if not isinstance(action_space, gym.spaces.Discrete):
        raise TypeError(
            f"DQN needs a Discrete action space, got {action_space}. "
            "Continuous control needs an actor-critic method such as SAC or TD3."
        )
    if not isinstance(observation_space, gym.spaces.Box) or len(observation_space.shape) != 1:
        raise TypeError(
            f"DQNAgent needs a 1-D Box observation space, got {observation_space}. "
            "Wrap the env with gymnasium.wrappers.FlattenObservation first."
        )
    return int(observation_space.shape[0]), int(action_space.n)


class DQNAgent:
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        config: DQNConfig | None = None,
        seed: int = 0,
        device: str = "cpu",
    ):
        self.obs_dim, self.n_actions = _check_spaces(observation_space, action_space)
        self.config = config or DQNConfig()
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        cfg = self.config
        self.q_net = QNetwork(self.obs_dim, self.n_actions, tuple(cfg.hidden_sizes)).to(self.device)
        self.target_net = copy.deepcopy(self.q_net)
        self.target_net.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, self.obs_dim, self.rng)
        self.steps = 0  # environment steps observed so far
        self.updates = 0  # gradient steps taken so far

    # ------------------------------------------------------------------ acting
    @property
    def epsilon(self) -> float:
        cfg = self.config
        frac = min(1.0, self.steps / max(1, cfg.eps_decay_steps))
        return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)

    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        """Epsilon-greedy action. ``greedy=True`` always exploits (for evaluation)."""
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.q_net(obs_t).argmax(dim=1).item())

    # ---------------------------------------------------------------- learning
    def observe(self, obs, action: int, reward: float, next_obs, terminated: bool) -> float | None:
        """Store one transition and train when it is time. Returns the loss if an update ran.

        Pass ``terminated``, not ``terminated or truncated``: a time-limit truncation
        is not a real end state, so its target must still bootstrap from next_obs.
        """
        self.buffer.add(obs, action, reward, next_obs, terminated)
        self.steps += 1
        cfg = self.config
        if self.steps < cfg.learning_starts or self.steps % cfg.train_freq != 0:
            return None
        losses = [self._gradient_step() for _ in range(cfg.gradient_steps)]
        return float(np.mean(losses))

    def compute_targets(
        self, rewards: torch.Tensor, next_obs: torch.Tensor, terminated: torch.Tensor
    ) -> torch.Tensor:
        """Bellman targets r + gamma * (1 - terminated) * Q_target(s', a*)."""
        with torch.no_grad():
            if self.config.double_dqn:
                # Double DQN: the online net picks a*, the target net scores it.
                next_actions = self.q_net(next_obs).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_obs).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.target_net(next_obs).max(dim=1).values
            return rewards + self.config.gamma * (1.0 - terminated) * next_q

    def _gradient_step(self) -> float:
        cfg = self.config
        batch = {k: torch.as_tensor(v, device=self.device) for k, v in self.buffer.sample(cfg.batch_size).items()}
        q = self.q_net(batch["obs"]).gather(1, batch["actions"].unsqueeze(1)).squeeze(1)
        targets = self.compute_targets(batch["rewards"], batch["next_obs"], batch["terminated"])
        loss = F.smooth_l1_loss(q, targets)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), cfg.max_grad_norm)
        self.optimizer.step()

        with torch.no_grad():
            for p, tp in zip(self.q_net.parameters(), self.target_net.parameters()):
                tp.lerp_(p, cfg.tau)
        self.updates += 1
        return float(loss.item())

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path, **extra) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
                "config": asdict(self.config),
                "obs_dim": self.obs_dim,
                "n_actions": self.n_actions,
                "steps": self.steps,
                **extra,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, env: gym.Env, device: str = "cpu") -> "DQNAgent":
        ckpt = torch.load(path, map_location=device, weights_only=True)
        config = DQNConfig(**{**ckpt["config"], "hidden_sizes": tuple(ckpt["config"]["hidden_sizes"])})
        agent = cls(env.observation_space, env.action_space, config, device=device)
        if (agent.obs_dim, agent.n_actions) != (ckpt["obs_dim"], ckpt["n_actions"]):
            raise ValueError(
                f"checkpoint is for obs_dim={ckpt['obs_dim']}, n_actions={ckpt['n_actions']}, "
                f"env has obs_dim={agent.obs_dim}, n_actions={agent.n_actions}"
            )
        agent.q_net.load_state_dict(ckpt["q_net"])
        agent.target_net.load_state_dict(ckpt["q_net"])
        agent.steps = ckpt.get("steps", 0)
        return agent
