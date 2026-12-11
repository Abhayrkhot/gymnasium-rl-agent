import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rl_agent.gridworld import DOWN, ENV_ID, LEFT, RIGHT, UP, GridWorldEnv, optimal_q_values
from rl_agent.q_learning import QLearningAgent, QLearningConfig, greedy_episode, train


def _env(**kwargs) -> gym.Env:
    return gym.make(ENV_ID, **kwargs)


def test_env_passes_gymnasium_checker_and_is_registered_with_50_step_limit():
    check_env(_env().unwrapped, skip_render_check=False)
    env = _env()
    assert env.spec.max_episode_steps == 50
    assert env.observation_space == gym.spaces.Discrete(25)
    assert env.action_space == gym.spaces.Discrete(4)
    state, info = env.reset(seed=0)
    assert state == 0 and info["position"] == (0, 0)


@pytest.mark.parametrize(
    ("start", "action", "reward", "end", "event"),
    [
        ((0, 0), RIGHT, -1.0, (0, 1), "move"),
        ((0, 0), DOWN, -1.0, (1, 0), "move"),
        ((0, 1), DOWN, -5.0, (0, 1), "obstacle"),  # (1, 1) is an obstacle
        ((2, 2), RIGHT, -5.0, (2, 2), "obstacle"),  # (2, 3) is an obstacle
        ((0, 0), UP, -5.0, (0, 0), "off_grid"),
        ((0, 0), LEFT, -5.0, (0, 0), "off_grid"),
        ((4, 3), RIGHT, 10.0, (4, 4), "goal"),
        ((3, 4), DOWN, 10.0, (4, 4), "goal"),
    ],
)
def test_reward_structure(start, action, reward, end, event):
    env = _env()
    env.reset(options={"start": start})
    _state, r, terminated, truncated, info = env.step(action)
    assert (r, info["position"], info["event"]) == (reward, end, event)
    assert terminated == (event == "goal")
    assert not truncated


def test_episode_is_truncated_after_50_steps():
    env = _env()
    env.reset(seed=0)
    total = 0.0
    for t in range(1, 51):
        _s, r, terminated, truncated, _info = env.step(UP)  # keeps bumping the top edge
        total += r
        assert not terminated
        assert truncated == (t == 50)
    assert total == -250.0


def test_reset_rejects_obstacle_and_goal_starts():
    env = _env()
    for bad in ((1, 1), (4, 4), (5, 0)):
        with pytest.raises(ValueError):
            env.reset(options={"start": bad})


def test_ansi_render_shows_agent_obstacles_and_goal():
    env = _env(render_mode="ansi")
    env.reset()
    assert env.render().splitlines() == [
        "A . . . .",
        ". # . . .",
        ". . . # .",
        ". # . . .",
        ". . . . G",
    ]


def test_planners_shortest_path_and_optimal_values():
    grid = GridWorldEnv()
    dist = grid.shortest_distances()
    assert dist[(0, 0)] == 8 and len(dist) == 22  # 25 cells minus 3 obstacles
    q_star = optimal_q_values(grid, gamma=0.99)
    # 7 moves at -1, then +10 on the 8th.
    expected = -sum(0.99**k for k in range(7)) + 0.99**7 * 10
    assert q_star[0].max() == pytest.approx(expected)
    assert q_star[0, UP] == pytest.approx(-5 + 0.99 * expected)


def test_q_update_bootstraps_on_truncation_but_not_on_goal():
    agent = QLearningAgent(25, 4, QLearningConfig(alpha=0.5, gamma=0.9))
    agent.q[7] = [0.0, 4.0, 0.0, 0.0]
    td = agent.update(2, DOWN, -1.0, 7, terminated=False)
    assert td == pytest.approx(-1.0 + 0.9 * 4.0)
    assert agent.q[2, DOWN] == pytest.approx(0.5 * (-1.0 + 3.6))
    agent.update(19, DOWN, 10.0, 24, terminated=True)
    assert agent.q[19, DOWN] == pytest.approx(5.0)


def test_epsilon_schedule_scales_with_budget_or_is_fixed():
    scaled = QLearningAgent(25, 4, QLearningConfig(eps_decay_fraction=0.5))
    assert scaled.epsilon(0, 1000) == pytest.approx(1.0)
    assert scaled.epsilon(250, 1000) == pytest.approx(0.505)
    assert scaled.epsilon(500, 1000) == pytest.approx(0.01)
    assert scaled.epsilon(900, 1000) == pytest.approx(0.01)
    fixed = QLearningAgent(25, 4, QLearningConfig(eps_decay_episodes=250))
    assert fixed.epsilon(250, 500) == fixed.epsilon(250, 2000) == pytest.approx(0.01)


def test_ties_break_at_random_so_a_zero_table_explores():
    agent = QLearningAgent(25, 4, seed=0)
    assert {agent.act(0, epsilon=0.0) for _ in range(100)} == {0, 1, 2, 3}
    assert agent.greedy(0) == 0


def test_training_learns_the_shortest_path_and_saves(tmp_path):
    agent, result = train(300, seed=0)
    assert result["final_eval"]["steps"] == 8
    assert result["final_eval"]["return"] == 3.0
    assert result["final_eval"]["path"][0] == [0, 0] and result["final_eval"]["path"][-1] == [4, 4]
    assert result["policy"]["optimal_paths"] >= 19
    assert len(result["history"]["return"]) == len(result["evals"]["steps"]) == 300
    agent.save(tmp_path / "q.npz")
    loaded = QLearningAgent.load(tmp_path / "q.npz")
    np.testing.assert_array_equal(loaded.q, agent.q)
    assert loaded.config == agent.config
    assert greedy_episode(_env(), loaded)["steps"] == 8


def test_fixed_schedule_runs_share_their_opening_episodes():
    """With the same seed and a fixed epsilon schedule, a longer budget only appends episodes."""
    config = QLearningConfig(eps_decay_episodes=50)
    _, short = train(100, seed=3, config=config)
    _, long = train(200, seed=3, config=config)
    assert long["history"]["return"][:100] == short["history"]["return"]


def test_on_episode_callback_sees_every_episode_and_changes_nothing():
    seen = []
    _agent, with_cb = train(60, seed=1, on_episode=lambda n, agent: seen.append((n, agent.q.copy())))
    _agent, without = train(60, seed=1)
    assert [n for n, _q in seen] == list(range(1, 61))
    assert with_cb["history"] == without["history"] and with_cb["evals"] == without["evals"]
    assert not np.array_equal(seen[0][1], seen[-1][1])


def test_demo_snapshots_and_terminal_replay(capsys):
    from rl_agent.gridworld_demo import snapshot_agents, terminal_demo

    copies, result = snapshot_agents(300, seed=0, at=(1, 15, 999))
    assert list(copies) == [1, 15, 300]  # 999 is past the budget; the last episode is always kept
    terminal_demo(copies, delay=0)
    out = capsys.readouterr().out
    assert "After 1 training episode: greedy agent, step 0" in out
    assert out.count("=> ") == 3
    assert f"=> reaches G in {result['final_eval']['steps']} steps" in out
