import gymnasium as gym
import numpy as np
import pytest
import torch

from rl_agent.agent import DQNAgent, DQNConfig, QNetwork, ReplayBuffer
from rl_agent.envs import make_env, run_episodes
from rl_agent.ppo import PPOAgent, PPOConfig
from rl_agent.registry import load_agent
from rl_agent.train import train


def _cartpole_agent(**config) -> DQNAgent:
    env = gym.make("CartPole-v1")
    return DQNAgent(env.observation_space, env.action_space, DQNConfig(**config))


def _buffer_rows(agent: DQNAgent) -> list[tuple]:
    b = agent.buffer
    return [
        (b.obs[i, 0].item(), b.rewards[i].item(), b.next_obs[i, 0].item(), b.terminated[i].item(), b.discounts[i].item())
        for i in range(len(b))
    ]


def test_replay_buffer_overwrites_oldest():
    buf = ReplayBuffer(capacity=3, obs_dim=1, rng=np.random.default_rng(0))
    for i in range(5):
        buf.add([i], i % 2, float(i), [i + 1], terminated=False, discount=0.99)
    assert len(buf) == 3
    assert sorted(buf.obs[:, 0].tolist()) == [2.0, 3.0, 4.0]
    batch = buf.sample(8)
    assert batch["obs"].shape == (8, 1)
    assert set(batch["rewards"].tolist()) <= {2.0, 3.0, 4.0}


def test_epsilon_decays_linearly_then_holds():
    agent = _cartpole_agent(eps_decay_steps=100)
    assert agent.epsilon == pytest.approx(1.0)
    agent.steps = 50
    assert agent.epsilon == pytest.approx(0.525)
    agent.steps = 10_000
    assert agent.epsilon == pytest.approx(0.05)


def test_targets_bootstrap_on_truncation_but_not_termination():
    agent = _cartpole_agent(gamma=0.9)
    next_obs = torch.zeros(2, 4)
    rewards = torch.ones(2)
    terminated = torch.tensor([1.0, 0.0])  # row 0 terminated, row 1 truncated or still running
    with torch.no_grad():
        best = agent.q_net(next_obs).argmax(dim=1, keepdim=True)
        next_q = agent.target_net(next_obs).gather(1, best).squeeze(1)
    targets = agent.compute_targets(rewards, next_obs, terminated)
    assert targets[0].item() == pytest.approx(1.0)
    assert targets[1].item() == pytest.approx(1.0 + 0.9 * next_q[1].item())


def test_n_step_returns_and_terminal_flush():
    agent = _cartpole_agent(gamma=0.5, n_step=3, learning_starts=10**9)
    obs = [np.full(4, float(i), dtype=np.float32) for i in range(6)]  # obs[i] is the state before step i+1
    for t in range(5):
        agent.observe(obs[t], 0, float(t + 1), obs[t + 1], terminated=(t == 4))
    # (start obs, n-step return, bootstrap obs, terminated, discount)
    assert _buffer_rows(agent) == [
        (0.0, 1 + 0.5 * 2 + 0.25 * 3, 3.0, 0.0, 0.125),
        (1.0, 2 + 0.5 * 3 + 0.25 * 4, 4.0, 0.0, 0.125),
        (2.0, 3 + 0.5 * 4 + 0.25 * 5, 5.0, 1.0, 0.125),
        (3.0, 4 + 0.5 * 5, 5.0, 1.0, 0.25),
        (4.0, 5.0, 5.0, 1.0, 0.5),
    ]


def test_n_step_truncation_still_bootstraps():
    agent = _cartpole_agent(gamma=0.5, n_step=3, learning_starts=10**9)
    obs = [np.full(4, float(i), dtype=np.float32) for i in range(3)]
    agent.observe(obs[0], 0, 1.0, obs[1], terminated=False)
    agent.observe(obs[1], 0, 2.0, obs[2], terminated=False, truncated=True)
    assert _buffer_rows(agent) == [(0.0, 2.0, 2.0, 0.0, 0.25), (1.0, 2.0, 2.0, 0.0, 0.5)]


def test_one_step_matches_plain_dqn_storage():
    agent = _cartpole_agent(gamma=0.99, learning_starts=10**9)
    agent.observe(np.zeros(4), 1, 1.0, np.ones(4), terminated=False)
    assert _buffer_rows(agent) == [(0.0, 1.0, 1.0, 0.0, pytest.approx(0.99))]


def test_dueling_head_mean_q_equals_state_value():
    net = QNetwork(obs_dim=4, n_actions=3, hidden_sizes=(16,), dueling=True)
    x = torch.randn(5, 4)
    q = net(x)
    assert q.shape == (5, 3)
    torch.testing.assert_close(q.mean(dim=1, keepdim=True), net.value(net.net(x)))


def test_rejects_continuous_actions():
    env = gym.make("Pendulum-v1")
    with pytest.raises(TypeError, match="Discrete action space"):
        DQNAgent(env.observation_space, env.action_space)
    with pytest.raises(TypeError, match="Discrete action space"):
        PPOAgent(env.observation_space, env.action_space)


def test_short_dqn_run_saves_loadable_checkpoint(tmp_path):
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
    agent = load_agent(tmp_path / "best.pt", env)
    assert isinstance(agent, DQNAgent)
    returns = run_episodes(env, lambda o: agent.act(o, greedy=True), n_episodes=2, seed=0)
    assert len(returns) == 2 and all(r >= 1 for r in returns)


def test_short_ppo_run_saves_loadable_checkpoint(tmp_path):
    config = PPOConfig(n_envs=2, n_steps=64, minibatch_size=32, n_epochs=2)
    metrics = train(
        algo="ppo",
        total_steps=512,
        config=config,
        eval_every=128,
        eval_episodes=2,
        final_eval_episodes=2,
        out_dir=tmp_path,
        stop_at_threshold=False,
        log=lambda _msg: None,
    )
    assert metrics["steps"] == 512  # 4 iterations of 2 envs x 64 steps
    assert metrics["gradient_steps"] == 4 * 2 * (128 // 32)
    assert len(metrics["evals"]) == 4
    assert metrics["episodes"], "episodes finished inside the vector env should be logged"

    env = make_env("CartPole-v1")
    agent = load_agent(tmp_path / "best.pt", env)
    assert isinstance(agent, PPOAgent)
    assert agent.act(env.reset(seed=0)[0], greedy=True) in (0, 1)
