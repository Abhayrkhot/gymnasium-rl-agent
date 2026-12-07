"""Deep Q-Network (DQN) agent for Gymnasium environments.

The agent works with any environment whose observation space is a 1-D ``Box``
and whose action space is ``Discrete`` (CartPole-v1, Acrobot-v1, MountainCar-v0,
LunarLander-v3, ...). It replaces the ``env.action_space.sample()`` call from the
Gymnasium "Basic Usage" loop with a learned epsilon-greedy policy.

Pieces:
* ``QNetwork``: an MLP that maps an observation to one Q-value per action,
  optionally with a dueling head (separate state-value and advantage streams).
* ``ReplayBuffer``: a fixed-size ring buffer of past transitions.
* ``DQNAgent``: epsilon-greedy acting, Double DQN targets over n-step returns,
  Huber loss and a soft-updated target network.

With the defaults (``dueling=False, n_step=1``) this is plain Double DQN.
"""

from __future__ import annotations

import copy
from collections import deque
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
    dueling: bool = False  # Q(s, a) = V(s) + A(s, a) - mean_a A(s, a)
    n_step: int = 1  # bootstrap after n rewards instead of 1


class QNetwork(nn.Module):
    """MLP that outputs Q(s, a) for every action a."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes: tuple[int, ...], dueling: bool = False):
        super().__init__()
        self.dueling = dueling
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for size in hidden_sizes:
            layers += [nn.Linear(in_dim, size), nn.ReLU()]
            in_dim = size
        if dueling:
            self.net = nn.Sequential(*layers)
            self.value = nn.Linear(in_dim, 1)
            self.advantage = nn.Linear(in_dim, n_actions)
        else:
            layers.append(nn.Linear(in_dim, n_actions))
            self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if not self.dueling:
            return self.net(obs)
        h = self.net(obs)
        adv = self.advantage(h)
        return self.value(h) + adv - adv.mean(dim=1, keepdim=True)


class ReplayBuffer:
    """Fixed-size ring buffer of (obs, action, return, next_obs, terminated, discount).

    ``discount`` is gamma**k, where k is how many rewards ``return`` sums (k = n_step,
    or fewer at the end of an episode).
    """

    def __init__(self, capacity: int, obs_dim: int, rng: np.random.Generator):
        self.capacity = capacity
        self.rng = rng
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.discounts = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(self, obs, action: int, reward: float, next_obs, terminated: bool, discount: float) -> None:
        i = self.pos
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.terminated[i] = float(terminated)
        self.discounts[i] = discount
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
            "discounts": self.discounts[idx],
        }


def check_spaces(observation_space: gym.Space, action_space: gym.Space) -> tuple[int, int]:
    if not isinstance(action_space, gym.spaces.Discrete):
        raise TypeError(
            f"this agent needs a Discrete action space, got {action_space}. "
            "Continuous control needs an algorithm such as SAC or TD3."
        )
    if not isinstance(observation_space, gym.spaces.Box) or len(observation_space.shape) != 1:
        raise TypeError(
            f"this agent needs a 1-D Box observation space, got {observation_space}. "
            "Wrap the env with gymnasium.wrappers.FlattenObservation first."
        )
    return int(observation_space.shape[0]), int(action_space.n)


class DQNAgent:
    algo = "dqn"

    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        config: DQNConfig | None = None,
        seed: int = 0,
        device: str = "cpu",
    ):
        self.obs_dim, self.n_actions = check_spaces(observation_space, action_space)
        self.config = config or DQNConfig()
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        cfg = self.config
        self.q_net = QNetwork(self.obs_dim, self.n_actions, tuple(cfg.hidden_sizes), cfg.dueling).to(self.device)
        self.target_net = copy.deepcopy(self.q_net)
        self.target_net.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, self.obs_dim, self.rng)
        self._pending: deque[tuple[np.ndarray, int, float]] = deque()  # steps not yet in the buffer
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
    def observe(
        self, obs, action: int, reward: float, next_obs, terminated: bool, truncated: bool = False
    ) -> float | None:
        """Record one env step and train when it is time. Returns the loss if an update ran.

        ``terminated`` and ``truncated`` are kept apart: a time-limit truncation is not a
        real end state, so its target still bootstraps from next_obs. Both end the
        episode, which flushes the partial n-step returns into the buffer.
        """
        self._pending.append((obs, action, reward))
        episode_over = terminated or truncated
        if episode_over or len(self._pending) == self.config.n_step:
            self._flush(next_obs, terminated, everything=episode_over)

        self.steps += 1
        cfg = self.config
        if self.steps < cfg.learning_starts or self.steps % cfg.train_freq != 0:
            return None
        losses = [self._gradient_step() for _ in range(cfg.gradient_steps)]
        return float(np.mean(losses))

    def _flush(self, next_obs, terminated: bool, everything: bool) -> None:
        """Turn the oldest pending step (or all of them) into n-step transitions.

        A transition starting at step t stores the return r_t + g r_{t+1} + ... over
        the pending rewards, the observation after the last of them, and g**k.
        """
        gamma = self.config.gamma
        while self._pending:
            ret, discount = 0.0, 1.0
            for _obs, _action, r in self._pending:
                ret += discount * r
                discount *= gamma
            first_obs, first_action, _ = self._pending.popleft()
            self.buffer.add(first_obs, first_action, ret, next_obs, terminated, discount)
            if not everything:
                break

    def compute_targets(
        self,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        terminated: torch.Tensor,
        discounts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Bellman targets R + g**k * (1 - terminated) * Q_target(s', a*)."""
        if discounts is None:
            discounts = torch.full_like(rewards, self.config.gamma)
        with torch.no_grad():
            if self.config.double_dqn:
                # Double DQN: the online net picks a*, the target net scores it.
                next_actions = self.q_net(next_obs).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_obs).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.target_net(next_obs).max(dim=1).values
            return rewards + discounts * (1.0 - terminated) * next_q

    def _gradient_step(self) -> float:
        cfg = self.config
        batch = {k: torch.as_tensor(v, device=self.device) for k, v in self.buffer.sample(cfg.batch_size).items()}
        q = self.q_net(batch["obs"]).gather(1, batch["actions"].unsqueeze(1)).squeeze(1)
        targets = self.compute_targets(batch["rewards"], batch["next_obs"], batch["terminated"], batch["discounts"])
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
                "algo": self.algo,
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
