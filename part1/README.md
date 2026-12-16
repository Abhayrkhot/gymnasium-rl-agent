# Part 1: a first RL agent with Gymnasium

The first assignment: go through Gymnasium's [Basic Usage](https://gymnasium.farama.org/introduction/basic_usage/)
guide and build a first reinforcement learning agent. The guide's first program drives CartPole-v1 with
`env.action_space.sample()` and notes that "real agents will be smarter". This part builds those smarter agents
with the same `make()` / `reset()` / `step()` loop, then takes them to a harder game:

* **CartPole-v1**: Double DQN balances the pole for the full 500 steps on every held-out episode.
* **LunarLander-v3**: three agents learn to land a spacecraft between the flags. They are a Double DQN, a
  Dueling Double DQN with 3-step returns, and PPO on 16 vector environments. All 9 runs (3 algorithms x 3
  seeds) solve it.


| random policy | trained agent (Dueling Double DQN, 3-step) |
|---|---|
| ![random](results/lunarlander/random.gif) | ![landing](results/lunarlander/landing_dqn_plus.gif) |
| crashes after 66 steps, return -129.9 | lands between the flags in 150 steps, return 286.3 |

Both clips start from the same state (reset seed 10000). Regenerate them with `python -m rl_agent.record`.

Every command below runs from this folder: `cd part1`.

## LunarLander-v3 results (measured on an Apple M4 CPU)

The lander sees 8 numbers (position, velocity, angle, angular velocity, two leg-contact flags) and picks one
of 4 actions each step: do nothing, fire the left engine, fire the main engine, or fire the right engine.
Landing between the flags earns 100-140 points plus a bonus for each leg touching down. Crashing costs 100,
and firing engines costs fuel. The task counts as solved at an average return of 200.

Every agent's best checkpoint is scored on the same 100 held-out start states (reset seeds 10000-10099):

| policy | seed | held-out return (100 episodes) | worst | best | first eval >= 200 | env steps | wall time |
|---|---|---|---|---|---|---|---|
| random | n/a | -180.5 +/- 105.5 | -482 | -9 | n/a | n/a | n/a |
| Double DQN | 0 | 269.4 +/- 61.5 | -5 | 317 | 150,000 | 500,000 | 612 s |
| Double DQN | 1 | 259.7 +/- 73.1 | 35 | 319 | 250,000 | 500,000 | 610 s |
| Double DQN | 2 | 278.0 +/- 26.9 | 158 | 324 | 150,000 | 500,000 | 616 s |
| Dueling Double DQN, 3-step | 0 | 260.1 +/- 65.8 | 5 | 318 | 200,000 | 500,000 | 679 s |
| Dueling Double DQN, 3-step | 1 | 271.4 +/- 96.6 | -575 | 323 | 50,000 | 500,000 | 676 s |
| Dueling Double DQN, 3-step | 2 | 279.7 +/- 44.9 | 40 | 320 | 100,000 | 500,000 | 677 s |
| PPO, 16 vector envs | 0 | 235.2 +/- 39.5 | 12 | 279 | 737,280 | 999,424 | 167 s |
| PPO, 16 vector envs | 1 | 267.1 +/- 21.4 | 224 | 310 | 409,600 | 999,424 | 155 s |
| PPO, 16 vector envs | 2 | 257.9 +/- 20.6 | 218 | 295 | 589,824 | 999,424 | 165 s |

| | Double DQN | Dueling Double DQN, 3-step | PPO |
|---|---|---|---|
| best checkpoint, mean of 3 seeds | 269.0 | 270.4 | 253.4 |
| greedy eval at the end of training, mean of 3 seeds | 151.4 | 270.3 | 254.5 |
| greedy eval averaged over the last 100k steps | 188.6 | 263.0 | 252.4 |
| wall time per run | about 10 min | about 11 min | under 3 min |

![LunarLander comparison](results/lunarlander/comparison.png)

What the numbers say:

* **All three solve the game.** Every run's best checkpoint averages over 200 on held-out episodes. The random
  policy averages -180.5.
* **The DQN upgrades buy speed and stability, not a higher peak.** The dueling head and 3-step returns are the
  only differences between the two DQN rows (`rl_agent/registry.py`). The best checkpoints score the same
  (270.4 vs 269.0). The upgraded agent first crossed 200 sooner on 2 of 3 seeds, though (50k and 100k vs 150k
  to 250k steps). It also held its skill to the end: plain Double DQN drifted down late in training, and
  one seed fell to 65 at its last evaluation. Without best-checkpoint selection, plain DQN would have
  shipped at 151 on average and the upgraded agent at 270.
* **PPO is the most consistent and fastest on the clock, but the least sample-efficient.** Two of its three
  seeds never scored below 218 on any held-out episode. Both DQN variants have rare bad episodes (worst -575).
  PPO needs about twice as many env steps. It still finishes in under 3 minutes instead of about 10, because it
  runs 16 environments at once and takes about 1 gradient step per 16 env steps, while DQN takes one per step.
* Wall times were measured with all 9 runs going at once, single-threaded, on the M4's 10 cores (4
  performance, 6 efficiency), so they are slower than a lone run.

Reproduce with `python -m rl_agent.benchmark --env LunarLander-v3 --algos dqn dqn_plus ppo --jobs 9` (about 12
minutes).

## CartPole-v1 results

**The game.** A pole stands on a cart that slides along a track. Each step the agent pushes the cart left or
right to keep the pole upright. It sees 4 numbers: the cart's position and speed, and the pole's angle and how
fast it is turning. It earns +1 for every step the pole stays up, so an episode's return is simply the number
of steps it lasted. The episode ends when the pole tips more than 12 degrees, when the cart runs off the
track, or after 500 steps.

CartPole-v1 caps episodes at 500 steps and counts as solved at an average of 475. The random policy's 21.7
below therefore means the pole falls after about 22 steps, while the trained Double DQN keeps it up for all
500.

| policy | held-out return (100 episodes) | min | max | env steps to solve | wall time |
|---|---|---|---|---|---|
| random (`env.action_space.sample()`) | 21.7 +/- 11.0 | 8 | 71 | n/a | n/a |
| Double DQN seed 0 | 500.0 +/- 0.0 | 500 | 500 | 62,500 | 24 s |
| Double DQN seed 1 | 500.0 +/- 0.0 | 500 | 500 | 57,500 | 22 s |
| Double DQN seed 2 | 500.0 +/- 0.0 | 500 | 500 | 55,000 | 21 s |

All three seeds reach the 500-step cap on every held-out episode. The seed 1 checkpoint also scores 500.0 on
100 further unseen start states (seeds 50000-50099). Wall times are for one run at a time, at about 2,600 env
steps per second.

![CartPole learning curves](results/cartpole/dqn/learning_curves.png)

The curves show the usual DQN shape on CartPole: quick progress to returns around 100-200, a long plateau (and
a brief collapse for seed 2 near 35k steps) while epsilon sits at its floor, then a sharp jump to 500.

Reproduce with `python -m rl_agent.benchmark` (about 70 s for all three seeds).

## Quick start

```bash
cd part1
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m rl_agent.random_agent                       # the guide's random-action loop, 100 episodes
python -m rl_agent.random_agent --render              # watch one random episode in a window
python -m rl_agent.train                              # Double DQN on CartPole-v1 (about 25 s)
python -m rl_agent.train --env LunarLander-v3 --algo ppo         # PPO on LunarLander (under 3 min)
python -m rl_agent.train --env LunarLander-v3 --algo dqn_plus    # upgraded DQN (about 11 min)
python -m rl_agent.evaluate results/lunarlander/ppo/seed1/best.pt                 # score a checkpoint
python -m rl_agent.evaluate results/lunarlander/dqn_plus/seed2/best.pt --render --episodes 3
python -m rl_agent.record results/lunarlander/ppo/seed1/best.pt --out landing.gif
pytest -q
```

`train` writes to `runs/` (ignored by git), so it never touches the saved results. `benchmark` (the command
under each results table) rewrites `results/`.

The agents work on any env with a 1-D `Box` observation and a `Discrete` action space, for example
`python -m rl_agent.train --env Acrobot-v1 --algo ppo`. Pairs without a preset get the default
hyperparameters and a 200k-step budget.

## How the Basic Usage concepts map to the code

| Guide concept | Where it shows up |
|---|---|
| `gym.make("CartPole-v1", render_mode=...)` | `rl_agent/envs.py: make_env`; `render_mode="human"` behind `--render`, `"rgb_array"` for GIFs, `None` for training (fastest) |
| `env.reset(seed=...)` | training resets with the run seed once; evaluation resets episode `i` with `seed + i` so every policy is scored on the same start states |
| `env.step(action)` returning `terminated` and `truncated` | Both end the episode, but only `terminated` stops bootstrapping. A time-limit truncation (500 steps in CartPole, 1000 in LunarLander) is not a failure. DQN still bootstraps its target from the next state, and PPO adds the critic's value of the final observation to the last reward. A crash (`terminated`) gets no future value. |
| `action_space` / `observation_space` | the agents read `observation_space.shape[0]` and `action_space.n` to size their networks and raise a clear error for unsupported spaces (e.g. Pendulum's continuous `Box` actions) |
| Wrappers | `gym.make` already adds `TimeLimit`, `OrderEnforcing`, `PassiveEnvChecker`; DQN training adds `RecordEpisodeStatistics`; `make_env` applies `FlattenObservation` to multi-dimensional `Box` observations |
| "Speed up training: use vectorized environments" | PPO collects experience from `gym.make_vec(..., num_envs=16)` in `SAME_STEP` autoreset mode, reading `info["final_obs"]` for episodes that just ended |
| "Record agent behavior" | `rl_agent/record.py` renders `rgb_array` frames into a GIF |
| "Agent performs randomly" | `rl_agent/random_agent.py` is the guide's loop verbatim, kept as the baseline |

## The agents

**Double DQN** (`rl_agent/agent.py`) learns a Q-value for every action and acts epsilon-greedily on it.

* Q-network: MLP with ReLU; 2 x 128 hidden units for CartPole, 2 x 256 for LunarLander.
* Exploration: epsilon decays linearly from 1.0 to 0.05 (over 20k steps for CartPole, 50k for LunarLander).
* Replay buffer: ring buffer (50k CartPole, 100k LunarLander), uniform minibatches of 128.
* Targets: Double DQN (the online net picks the next action, the target net scores it), discount 0.99.
* Optimisation: Huber loss, Adam (lr 5e-4), gradient-norm clip 10, one gradient step per env step, soft
  target update with tau 0.005.

**Dueling Double DQN with 3-step returns** (`--algo dqn_plus`) is the same agent with two switches on:

* Dueling head: the network splits into a state-value stream V(s) and an advantage stream A(s, a), combined as
  Q = V + A - mean(A). The agent can learn how good a state is without learning every action's value
  separately. Useful in LunarLander, where most of the time the action barely matters.
* n-step returns (n = 3): each target sums 3 real rewards before bootstrapping, r1 + g r2 + g^2 r3 + g^3 Q(s3).
  Reward information propagates 3 times faster. Episode ends flush the partial returns, and a truncation
  still bootstraps.

**PPO** (`rl_agent/ppo.py`) learns the policy directly, with an actor that outputs action probabilities and a
critic that scores states (separate 2 x 64 tanh MLPs). Each iteration it:

* collects 1,024 steps from each of 16 environment copies,
* scores each step with Generalized Advantage Estimation (discount 0.999, lambda 0.98),
* takes 4 epochs of minibatch-64 gradient steps on the clipped objective (clip 0.2, entropy bonus 0.01).

**Model selection** (all agents): a greedy evaluation over 20 episodes runs on fixed start states every 2,500
steps (CartPole) or 25,000 steps (LunarLander). The best one is saved as `best.pt`. CartPole training stops at
the first evaluation that reaches 475. LunarLander always uses its full budget. The reported score is that
checkpoint re-scored on 100 different held-out start states.

## Layout

```
part1/
  rl_agent/
    agent.py         QNetwork (plain or dueling), ReplayBuffer, DQNAgent with n-step returns
    ppo.py           ActorCritic, PPOAgent (vector-env rollouts, GAE, clipped updates)
    registry.py      algorithm names, per-env presets, load_agent
    envs.py          make_env, run_episodes, summarize
    random_agent.py  the guide's random-action loop (baseline)
    train.py         training loops with shared periodic greedy evaluation
    evaluate.py      score or render a checkpoint
    record.py        save an episode as a GIF
    benchmark.py     algorithms x seeds in parallel + random baseline + summary table and plots
    plots.py         learning-curve and comparison figures
  tests/test_agent.py  buffer, epsilon, terminated vs truncated targets, n-step returns, dueling head,
                       space checks, DQN and PPO train/save/load
  results/cartpole/      CartPole benchmark (checkpoints, metrics, plots, summary)
  results/lunarlander/   LunarLander benchmark, comparison plot, GIFs
```
