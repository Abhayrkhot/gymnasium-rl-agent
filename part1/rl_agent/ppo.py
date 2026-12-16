"""Proximal Policy Optimization (PPO) agent on Gymnasium vector environments.

Where DQN learns a value for every action and acts greedily on it, PPO learns
the policy directly: an actor network outputs action probabilities and a
critic network estimates how good the current state is. Each iteration:

1. Run ``n_envs`` copies of the environment for ``n_steps`` steps each with the
   current policy (``gym.make_vec``, the guide's "speed up training" step).
2. Score every step with Generalized Advantage Estimation (GAE): how much better
   the outcome was than the critic expected.
3. Take several epochs of minibatch gradient steps on the clipped PPO objective,
   which raises the probability of better-than-expected actions but never moves
   the policy far from the one that collected the data.

The vector env runs in ``SAME_STEP`` autoreset mode: when a copy finishes an
episode, ``step`` returns the first observation of the next one and puts the
real last observation in ``info["final_obs"]``. Time-limit truncations
bootstrap from the critic's value of that final observation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from gymnasium.vector import AutoresetMode
from torch.distributions import Categorical

from rl_agent.agent import check_spaces


@dataclass
class PPOConfig:
    """Hyperparameters. The defaults are tuned for LunarLander-v3."""

    n_envs: int = 16  # parallel environment copies
    n_steps: int = 1024  # steps per copy per rollout (rollout = n_envs * n_steps transitions)
    gamma: float = 0.999
    gae_lambda: float = 0.98
    n_epochs: int = 4  # passes over each rollout
    minibatch_size: int = 64
    lr: float = 3e-4
    clip_coef: float = 0.2  # policy ratio is clipped to [1 - clip, 1 + clip]
    ent_coef: float = 0.01  # entropy bonus keeps the policy exploring
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden_sizes: tuple[int, ...] = (64, 64)


def _mlp(in_dim: int, hidden_sizes: tuple[int, ...], out_dim: int, out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for size in hidden_sizes:
        linear = nn.Linear(in_dim, size)
        nn.init.orthogonal_(linear.weight, gain=np.sqrt(2))
        nn.init.zeros_(linear.bias)
        layers += [linear, nn.Tanh()]
        in_dim = size
    head = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(head.weight, gain=out_gain)
    nn.init.zeros_(head.bias)
    layers.append(head)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes: tuple[int, ...]):
        super().__init__()
        # Small output gain on the actor so the initial policy is close to uniform.
        self.actor = _mlp(obs_dim, hidden_sizes, n_actions, out_gain=0.01)
        self.critic = _mlp(obs_dim, hidden_sizes, 1, out_gain=1.0)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def forward(self, obs: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        return Categorical(logits=self.actor(obs)), self.value(obs)


class PPOAgent:
    algo = "ppo"

    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        config: PPOConfig | None = None,
        seed: int = 0,
        device: str = "cpu",
    ):
        self.obs_dim, self.n_actions = check_spaces(observation_space, action_space)
        self.config = config or PPOConfig()
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.model = ActorCritic(self.obs_dim, self.n_actions, tuple(self.config.hidden_sizes)).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.lr, eps=1e-5)
        self.steps = 0
        self.updates = 0

    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        """Most likely action when ``greedy``, otherwise a sample from the policy."""
        with torch.no_grad():
            logits = self.model.actor(torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0))
            if greedy:
                return int(logits.argmax(dim=1).item())
            return int(Categorical(logits=logits).sample().item())

    # ---------------------------------------------------------------- training
    def learn(
        self,
        env_id: str,
        total_steps: int,
        seed: int,
        on_episode: Callable[[int, float, int], None],
        on_iteration: Callable[[int, dict], bool],
    ) -> None:
        """Train for ``total_steps`` env steps (summed over all copies).

        ``on_episode(step, return, length)`` fires when any copy finishes an episode;
        ``on_iteration(step, stats)`` fires after each update and returns True to stop.
        """
        cfg, dev = self.config, self.device
        envs = gym.make_vec(
            env_id,
            num_envs=cfg.n_envs,
            vectorization_mode="sync",
            vector_kwargs={"autoreset_mode": AutoresetMode.SAME_STEP},
        )
        check_spaces(envs.single_observation_space, envs.single_action_space)
        shape = (cfg.n_steps, cfg.n_envs)
        obs_buf = torch.zeros(shape + (self.obs_dim,), device=dev)
        act_buf = torch.zeros(shape, dtype=torch.long, device=dev)
        logp_buf = torch.zeros(shape, device=dev)
        rew_buf = torch.zeros(shape, device=dev)
        done_buf = torch.zeros(shape, device=dev)
        val_buf = torch.zeros(shape, device=dev)

        ep_return = np.zeros(cfg.n_envs)
        ep_length = np.zeros(cfg.n_envs, dtype=np.int64)
        obs, _info = envs.reset(seed=seed)  # copy i is seeded with seed + i
        n_iterations = max(1, total_steps // (cfg.n_envs * cfg.n_steps))

        for _iteration in range(n_iterations):
            # 1. Collect a rollout with the current policy.
            for t in range(cfg.n_steps):
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=dev)
                with torch.no_grad():
                    dist, value = self.model(obs_t)
                    action = dist.sample()
                next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
                self.steps += cfg.n_envs

                learn_reward = reward.astype(np.float32)
                if truncated.any():
                    # Cut off by the time limit, not finished: add the critic's estimate of
                    # what the rest of the episode was worth.
                    idx = np.flatnonzero(truncated)
                    final = torch.as_tensor(np.stack(info["final_obs"][idx]), dtype=torch.float32, device=dev)
                    with torch.no_grad():
                        learn_reward[idx] += cfg.gamma * self.model.value(final).cpu().numpy()

                obs_buf[t], act_buf[t], val_buf[t] = obs_t, action, value
                logp_buf[t] = dist.log_prob(action)
                rew_buf[t] = torch.as_tensor(learn_reward, device=dev)
                done = terminated | truncated
                done_buf[t] = torch.as_tensor(done, dtype=torch.float32, device=dev)

                ep_return += reward
                ep_length += 1
                for i in np.flatnonzero(done):
                    on_episode(self.steps, float(ep_return[i]), int(ep_length[i]))
                    ep_return[i], ep_length[i] = 0.0, 0
                obs = next_obs

            # 2. Generalized Advantage Estimation, walking the rollout backwards.
            with torch.no_grad():
                next_value = self.model.value(torch.as_tensor(obs, dtype=torch.float32, device=dev))
            advantages = torch.zeros(shape, device=dev)
            last_gae = torch.zeros(cfg.n_envs, device=dev)
            for t in reversed(range(cfg.n_steps)):
                not_done = 1.0 - done_buf[t]
                following = next_value if t == cfg.n_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + cfg.gamma * following * not_done - val_buf[t]
                last_gae = delta + cfg.gamma * cfg.gae_lambda * not_done * last_gae
                advantages[t] = last_gae
            returns = advantages + val_buf

            # 3. Clipped-objective updates over shuffled minibatches.
            b_obs = obs_buf.reshape(-1, self.obs_dim)
            b_act, b_logp = act_buf.reshape(-1), logp_buf.reshape(-1)
            b_adv, b_ret = advantages.reshape(-1), returns.reshape(-1)
            batch = b_obs.shape[0]
            clip_fracs, kls, losses = [], [], []
            for _epoch in range(cfg.n_epochs):
                order = torch.as_tensor(self.rng.permutation(batch), device=dev)
                for start in range(0, batch, cfg.minibatch_size):
                    mb = order[start : start + cfg.minibatch_size]
                    dist, value = self.model(b_obs[mb])
                    log_ratio = dist.log_prob(b_act[mb]) - b_logp[mb]
                    ratio = log_ratio.exp()
                    adv = b_adv[mb]
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                    policy_loss = torch.max(
                        -adv * ratio, -adv * ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)
                    ).mean()
                    value_loss = 0.5 * (value - b_ret[mb]).pow(2).mean()
                    entropy = dist.entropy().mean()
                    loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                    self.optimizer.step()
                    self.updates += 1

                    with torch.no_grad():
                        kls.append(((ratio - 1) - log_ratio).mean().item())
                        clip_fracs.append(((ratio - 1).abs() > cfg.clip_coef).float().mean().item())
                        losses.append(loss.item())

            stats = {"loss": float(np.mean(losses)), "approx_kl": float(np.mean(kls)), "clip_frac": float(np.mean(clip_fracs))}
            if on_iteration(self.steps, stats):
                break
        envs.close()

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path, **extra) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algo": self.algo,
                "model": self.model.state_dict(),
                "config": asdict(self.config),
                "obs_dim": self.obs_dim,
                "n_actions": self.n_actions,
                "steps": self.steps,
                **extra,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, env: gym.Env, device: str = "cpu") -> "PPOAgent":
        ckpt = torch.load(path, map_location=device, weights_only=True)
        config = PPOConfig(**{**ckpt["config"], "hidden_sizes": tuple(ckpt["config"]["hidden_sizes"])})
        agent = cls(env.observation_space, env.action_space, config, device=device)
        if (agent.obs_dim, agent.n_actions) != (ckpt["obs_dim"], ckpt["n_actions"]):
            raise ValueError("checkpoint does not match the environment's spaces")
        agent.model.load_state_dict(ckpt["model"])
        agent.steps = ckpt.get("steps", 0)
        return agent
