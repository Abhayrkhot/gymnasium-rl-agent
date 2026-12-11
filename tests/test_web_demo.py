"""The browser demo in docs/ re-implements the grid world and Q-learning in JavaScript.

These tests run docs/gridworld.js under Node.js and compare it with the Python code, so the
demo cannot drift from the environment and agent the results come from. They are skipped
when Node.js is not installed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from rl_agent import gridworld as gw
from rl_agent.plots import _rolling
from rl_agent.q_learning import QLearningAgent, QLearningConfig, greedy_episode, policy_report, train

DOCS = Path(__file__).resolve().parents[1] / "docs"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def run_js(body: str, data=None):
    """Run ``body`` as an ES module with the demo's module imported as ``G``; return its printed JSON."""
    script = (
        f"import * as G from {json.dumps((DOCS / 'gridworld.js').as_uri())};\n"
        f"const DATA = {json.dumps(data)};\n"
        "const out = (v) => console.log(JSON.stringify(v, (k, x) => (x instanceof Float64Array ? Array.from(x) : x)));\n"
        f"{body}"
    )
    done = subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _grid() -> gw.GridWorldEnv:
    return gym.make(gw.ENV_ID).unwrapped


def test_constants_match():
    js = run_js(
        "out({SIZE: G.SIZE, START: G.START, GOAL: G.GOAL, OBSTACLES: G.OBSTACLES, MAX: G.MAX_EPISODE_STEPS,"
        " rewards: [G.REWARD_GOAL, G.REWARD_MOVE, G.REWARD_OBSTACLE, G.REWARD_OFF_GRID],"
        " names: G.ACTION_NAMES, deltas: G.ACTION_DELTAS, policyStates: G.POLICY_STATES});"
    )
    grid = _grid()
    assert js["SIZE"] == gw.SIZE and tuple(js["START"]) == gw.START and tuple(js["GOAL"]) == gw.GOAL
    assert sorted(map(tuple, js["OBSTACLES"])) == sorted(gw.OBSTACLES)
    assert js["MAX"] == gw.MAX_EPISODE_STEPS == gym.make(gw.ENV_ID).spec.max_episode_steps
    assert js["rewards"] == [gw.REWARD_GOAL, gw.REWARD_MOVE, gw.REWARD_OBSTACLE, gw.REWARD_OFF_GRID]
    assert tuple(js["names"]) == gw.ACTION_NAMES
    assert [tuple(d) for d in js["deltas"]] == list(gw.ACTION_DELTAS)
    assert js["policyStates"] == [grid.to_state(c) for c in grid.free_cells() if c != grid.goal]


def test_every_transition_matches():
    js = run_js(
        "const t = []; for (let s = 0; s < G.N_STATES; s++) for (let a = 0; a < G.N_ACTIONS; a++) t.push(G.transition(s, a)); out(t);"
    )
    grid = _grid()
    i = 0
    for s in range(grid.observation_space.n):
        for a in range(grid.action_space.n):
            nxt, reward, terminated, event = grid.transition(grid.to_cell(s), a)
            assert js[i] == {"next": grid.to_state(nxt), "reward": reward, "terminated": terminated, "event": event}, (s, a)
            i += 1


def test_shortest_distances_and_optimal_values_match():
    js = run_js("out({dist: G.shortestDistances(), q: G.optimalQValues(0.99)});")
    grid = _grid()
    dist = grid.shortest_distances()
    for s in range(grid.observation_space.n):
        cell = grid.to_cell(s)
        assert js["dist"][s] == dist.get(cell, -1)
    np.testing.assert_allclose(np.array(js["q"]).reshape(25, 4), gw.optimal_q_values(grid, 0.99), atol=1e-9)


@pytest.mark.parametrize(("budget", "decay_episodes"), [(500, 0), (2000, 0), (1000, 250)])
def test_epsilon_schedule_matches(budget, decay_episodes):
    episodes = [0, 1, 124, 125, 249, 250, 251, 499, budget // 2, budget - 1]
    js = run_js(
        "const a = new G.QLearningAgent({epsDecayEpisodes: DATA.decay}); out(DATA.eps.map((e) => a.epsilon(e, DATA.budget)));",
        {"decay": decay_episodes, "eps": episodes, "budget": budget},
    )
    agent = QLearningAgent(25, 4, QLearningConfig(eps_decay_episodes=decay_episodes))
    np.testing.assert_allclose(js, [agent.epsilon(e, budget) for e in episodes], atol=1e-12)


def test_q_update_sequence_matches():
    """Feed both agents the same 2,000 transitions (random actions, real env) and compare the tables."""
    grid = _grid()
    rng = np.random.default_rng(7)
    steps = []
    for _ in range(2000):
        s = int(rng.choice([grid.to_state(c) for c in grid.free_cells() if c != grid.goal]))
        a = int(rng.integers(4))
        nxt, reward, terminated, _event = grid.transition(grid.to_cell(s), a)
        steps.append([s, a, reward, grid.to_state(nxt), terminated])
    js = run_js(
        "const a = new G.QLearningAgent(); const td = DATA.map(([s, x, r, n, t]) => a.update(s, x, r, n, t)); out({q: a.q, td});",
        steps,
    )
    agent = QLearningAgent(25, 4)
    td = [agent.update(s, a, r, n, t) for s, a, r, n, t in steps]
    np.testing.assert_allclose(np.array(js["q"]).reshape(25, 4), agent.q, atol=1e-12)
    np.testing.assert_allclose(js["td"], td, atol=1e-12)


def test_greedy_policy_and_report_match_on_a_trained_table():
    agent, _ = train(300, seed=0)
    q = agent.q.copy()
    q[0] = q[0].max()  # a full tie: both sides must pick the lowest index (Up)
    agent.q = q
    js = run_js(
        "const a = new G.QLearningAgent(); a.q = Float64Array.from(DATA); const qs = G.optimalQValues(0.99);"
        " const r = G.policyReport(a, qs, G.optimalActionSets(qs), G.shortestDistances());"
        " const g = G.greedyEpisode(a, 1);"
        " out({greedy: [...Array(25).keys()].map((s) => a.greedy(s)), report: r, path: g.path, steps: g.steps, ret: g.return});",
        q.ravel().tolist(),
    )
    env = gym.make(gw.ENV_ID)
    grid: gw.GridWorldEnv = env.unwrapped
    assert js["greedy"] == [agent.greedy(s) for s in range(25)]
    assert js["greedy"][0] == gw.UP
    py = policy_report(env, agent)
    r = js["report"]
    assert (r["cells"], r["optimalActions"], r["optimalPaths"], r["reachesGoal"]) == (
        py["cells"], py["optimal_actions"], py["optimal_paths"], py["reaches_goal"],
    )
    assert r["valueErrorMean"] == pytest.approx(py["value_error_mean"], abs=1e-12)
    assert r["valueErrorStart"] == pytest.approx(py["value_error_start"], abs=1e-12)
    ep = greedy_episode(env, agent, start=(0, 1))
    assert js["path"] == [grid.to_state(c) for c in ep["path"]]
    assert (js["steps"], js["ret"]) == (ep["steps"], ep["return"])


def test_moving_average_matches():
    values = np.random.default_rng(3).normal(-20, 30, 350).round(3).tolist()
    js = run_js("out(G.rolling(DATA, 100));", values)
    np.testing.assert_allclose(js, _rolling(values, 100), atol=1e-9)


def test_browser_trainer_learns_like_the_python_agent():
    """Different random numbers than numpy, so compare outcomes, not runs: with 1,000 episodes the
    Python agent finds the 8-step path on every seed, and its 100-episode average first reaches
    2.5 at episodes 544 to 568."""
    js = run_js(
        "out(DATA.map((seed) => { const t = new G.Trainer(1000, seed); while (!t.done) t.runEpisode();"
        " const g = G.greedyEpisode(t.agent); const ma = G.rolling(t.history.return, 100);"
        " return {steps: g.steps, ret: g.return, ma: ma.findIndex((v) => v >= 2.5) + 1,"
        " n: t.history.return.length, evals: t.evals.steps.length, eps: t.history.epsilon}; }));",
        list(range(5)),
    )
    for run in js:
        assert (run["steps"], run["ret"]) == (8, 3)
        assert run["n"] == run["evals"] == 1000
        assert 500 <= run["ma"] <= 650
        assert run["eps"][0] == 1.0 and run["eps"][500] == pytest.approx(0.01)
