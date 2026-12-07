# gymnasium-rl-agent

A Deep Q-Network (DQN) agent built on the [Gymnasium](https://gymnasium.farama.org/) API, following the
[Basic Usage](https://gymnasium.farama.org/introduction/basic_usage/) guide. The guide's first program drives
CartPole-v1 with `env.action_space.sample()` and notes that "real agents will be smarter". This repo is that
smarter agent: same `make()` / `reset()` / `step()` loop, with the random action replaced by a learned
epsilon-greedy policy over a neural Q-function.

## Results (CartPole-v1, measured on an Apple M4 CPU)

Each policy is scored on the same 100 held-out start states (reset seeds 10000-10099). CartPole-v1 caps
episodes at 500 steps and counts as solved at an average of 475.

| policy | held-out return (100 episodes) | min | max | env steps to solve | wall time |
|---|---|---|---|---|---|
| random (`env.action_space.sample()`) | 21.7 +/- 11.0 | 8 | 71 | n/a | n/a |
| DQN seed 0 | 500.0 +/- 0.0 | 500 | 500 | 62,500 | 24 s |
| DQN seed 1 | 500.0 +/- 0.0 | 500 | 500 | 57,500 | 22 s |
| DQN seed 2 | 500.0 +/- 0.0 | 500 | 500 | 55,000 | 21 s |

All three seeds reach the 500-step cap on every held-out episode. The seed 1 checkpoint also scores 500.0 on
100 further unseen start states (seeds 50000-50099). Training runs at about 2,600 env steps per second on one
CPU thread, including the periodic evaluations.

![Learning curves](results/cartpole/learning_curves.png)

The curves show the usual DQN shape on CartPole: quick progress to returns around 100-200, a long plateau (and
a brief collapse for seed 2 near 35k steps) while epsilon sits at its floor, then a sharp jump to 500. That
instability is why training keeps the best evaluated checkpoint rather than the last one.

Reproduce with `python -m rl_agent.benchmark` (about 70 s for all three seeds).

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m rl_agent.random_agent              # the guide's random-action loop, 100 episodes
python -m rl_agent.random_agent --render     # watch one random episode in a window
python -m rl_agent.train                     # train DQN on CartPole-v1 (about 30 s on an M4 CPU)
python -m rl_agent.evaluate results/cartpole/seed0/best.pt            # score a checkpoint
python -m rl_agent.evaluate results/cartpole/seed0/best.pt --render --episodes 3
python -m rl_agent.benchmark                 # 3 seeds + random baseline, writes results/cartpole
pytest -q
```

`train` works on any env with a 1-D `Box` observation and a `Discrete` action space, for example
`python -m rl_agent.train --env Acrobot-v1 --steps 150000`. LunarLander-v3 also fits once
`pip install "gymnasium[box2d]"` is installed.

## How the Basic Usage concepts map to the code

| Guide concept | Where it shows up |
|---|---|
| `gym.make("CartPole-v1", render_mode=...)` | `rl_agent/envs.py: make_env`; `render_mode="human"` behind `--render`, `None` for training (fastest) |
| `env.reset(seed=...)` | training resets with the run seed once; evaluation resets episode `i` with `seed + i` so every policy is scored on the same start states |
| `env.step(action)` returning `terminated` and `truncated` | `rl_agent/train.py` ends the episode on either, but the replay buffer stores only `terminated`. A 500-step time-limit truncation is not a failure, so its Q-target still bootstraps from the next state. A pole that falls (`terminated`) gets no future value. |
| `action_space` / `observation_space` | `DQNAgent` reads `observation_space.shape[0]` and `action_space.n` to size the network and raises a clear error for unsupported spaces (e.g. Pendulum's continuous `Box` actions) |
| Wrappers | `gym.make` already adds `TimeLimit`, `OrderEnforcing`, `PassiveEnvChecker`; training adds `RecordEpisodeStatistics` for episode returns and lengths; `make_env` applies `FlattenObservation` to multi-dimensional `Box` observations |
| "Agent performs randomly" | `rl_agent/random_agent.py` is the guide's loop verbatim, kept as the baseline |

## The agent

`rl_agent/agent.py` (about 230 lines of PyTorch):

* **Q-network**: MLP 4 -> 128 -> 128 -> 2 (ReLU), one Q-value per action.
* **Exploration**: epsilon-greedy, epsilon decays linearly from 1.0 to 0.05 over the first 20k env steps
  (the Training an Agent guide's exploration/exploitation trade-off).
* **Replay buffer**: 50k-transition ring buffer, uniform minibatches of 128, learning starts after 1k steps.
* **Targets**: Double DQN (online net picks the next action, target net scores it), discount 0.99,
  `(1 - terminated)` mask.
* **Optimisation**: Huber loss, Adam (lr 5e-4), gradient-norm clip 10, one gradient step per env step.
* **Target network**: soft (Polyak) update with tau 0.005 after every gradient step.
* **Model selection**: a greedy evaluation over 20 episodes every 2,500 steps; the best one is saved as
  `best.pt`, and training stops once that evaluation reaches the env's `reward_threshold` (475 for
  CartPole-v1). DQN on CartPole is known to oscillate after it first solves the task, so the reported score
  is the saved checkpoint, re-scored on 100 held-out start states it never saw during training.

## Layout

```
rl_agent/
  agent.py         QNetwork, ReplayBuffer, DQNAgent (act, observe, save, load)
  envs.py          make_env, run_episodes, summarize
  random_agent.py  the guide's random-action loop (baseline)
  train.py         training loop with periodic greedy evaluation
  evaluate.py      score or render a checkpoint
  benchmark.py     multi-seed run + random baseline + summary table and plot
  plots.py         learning-curve figure
tests/test_agent.py  buffer, epsilon schedule, terminated vs truncated targets, space checks, train/save/load
results/cartpole/    committed benchmark output (checkpoints, metrics.json, plots, summary)
```
