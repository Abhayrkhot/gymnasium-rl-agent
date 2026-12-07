import gymnasium as gym
import numpy as np
import pytest
import torch

from rl_agent.agent import DQNAgent, DQNConfig, ReplayBuffer
from rl_agent.envs import make_env, run_episodes
from rl_agent.train import train


def test_replay_buffer_overwrites_oldest():
    buf = ReplayBuffer(capacity=3, obs_dim=1, rng=np.random.default_rng(0))
    for i in range(5):
        buf.add([i], i % 2, float(i), [i + 1], terminated=False)
    assert len(buf) == 3
    assert sorted(buf.obs[:, 0].tolist()) == [2.0, 3.0, 4.0]
    batch = buf.sample(8)
    assert batch["obs"].shape == (8, 1)
    assert set(batch["rewards"].tolist()) <= {2.0, 3.0, 4.0}


def test_epsilon_decays_linearly_then_holds():
    env = gym.make("CartPole-v1")
    agent = DQNAgent(env.observation_space, env.action_space, DQNConfig(eps_decay_steps=100))
    assert agent.epsilon == pytest.approx(1.0)
    agent.steps = 50
    assert agent.epsilon == pytest.approx(0.525)
    agent.steps = 10_000
    assert agent.epsilon == pytest.approx(0.05)


def test_targets_bootstrap_on_truncation_but_not_termination():
    env = gym.make("CartPole-v1")
    agent = DQNAgent(env.observation_space, env.action_space, DQNConfig(gamma=0.9))
    next_obs = torch.zeros(2, 4)
    rewards = torch.ones(2)
    terminated = torch.tensor([1.0, 0.0])  # row 0 terminated, row 1 truncated or still running
    with torch.no_grad():
        best = agent.q_net(next_obs).argmax(dim=1, keepdim=True)
        next_q = agent.target_net(next_obs).gather(1, best).squeeze(1)
    targets = agent.compute_targets(rewards, next_obs, terminated)
    assert targets[0].item() == pytest.approx(1.0)
    assert targets[1].item() == pytest.approx(1.0 + 0.9 * next_q[1].item())


def test_rejects_continuous_actions():
    env = gym.make("Pendulum-v1")
    with pytest.raises(TypeError, match="Discrete action space"):
        DQNAgent(env.observation_space, env.action_space)


def test_short_training_run_saves_loadable_checkpoint(tmp_path):
    config = DQNConfig(learning_starts=100, buffer_size=1_000, batch_size=32, eps_decay_steps=500)
    metrics = train(
        total_steps=600,
        config=config,
        eval_every=300,
        eval_episodes=2,
        final_eval_episodes=2,
        out_dir=tmp_path,
        log=lambda _msg: None,
    )
    assert metrics["steps"] == 600
    assert metrics["gradient_steps"] == 501  # updates at steps 100..600
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "learning_curve.png").exists()

    env = make_env("CartPole-v1")
    agent = DQNAgent.load(tmp_path / "best.pt", env)
    returns = run_episodes(env, lambda o: agent.act(o, greedy=True), n_episodes=2, seed=0)
    assert len(returns) == 2 and all(r >= 1 for r in returns)
