# gymnasium-rl-agent

Reinforcement learning agents built on the [Gymnasium](https://gymnasium.farama.org/) API, following the
[Basic Usage](https://gymnasium.farama.org/introduction/basic_usage/) guide. The guide's first program drives
CartPole-v1 with `env.action_space.sample()` and notes that "real agents will be smarter". This repo builds
those smarter agents with the same `make()` / `reset()` / `step()` loop, then takes them to a harder game:

* **CartPole-v1**: Double DQN balances the pole for the full 500 steps on every held-out episode.
* **LunarLander-v3**: three agents learn to land a spacecraft between the flags. They are a Double DQN, a
  Dueling Double DQN with 3-step returns, and PPO on 16 vector environments. All 9 runs (3 algorithms x 3
  seeds) solve it.
* **Grid world (custom env)**: a 5 x 5 grid-world environment written against the same API, and a tabular
  Q-learning agent that learns to reach the goal around three obstacles. It is trained with 500, 1,000,
  2,000, 3,000, 4,000 and 5,000 episodes and the six are compared ([results](#grid-world-q-learning)).
  **[Live demo](https://abhayrkhot.github.io/gymnasium-rl-agent/)**: train it in your browser and watch it learn.

| random policy | trained agent (Dueling Double DQN, 3-step) |
|---|---|
| ![random](results/lunarlander/random.gif) | ![landing](results/lunarlander/landing_dqn_plus.gif) |
| crashes after 66 steps, return -129.9 | lands between the flags in 150 steps, return 286.3 |

Both clips start from the same state (reset seed 10000). Regenerate them with `python -m rl_agent.record`.

## Grid world Q-learning

A custom Gymnasium environment (`GridWorld-v0`, `rl_agent/gridworld.py`) and a tabular Q-learning agent
(`rl_agent/q_learning.py`). The agent learns by trial and error to cross a 5 x 5 grid from (0, 0) to (4, 4)
without stepping onto three obstacles.

### Live demo

**[Open the interactive demo](https://abhayrkhot.github.io/gymnasium-rl-agent/)**. It trains the agent in your browser. Pick 10 to 5,000
episodes and a seed, press Train, and watch the Q-table fill in, the return curve climb and the greedy path
drop to 8 steps. Then click any cell to watch the greedy agent walk from there. The page (`docs/`) is a
JavaScript port of `gridworld.py` and `q_learning.py`. `tests/test_web_demo.py` runs it under Node.js and
checks it against the Python code: every transition, the Q update, the epsilon schedule, the greedy policy
and its score.

![The greedy agent after 1, 15, 40 and 1,000 training episodes](results/gridworld/greedy_agent.gif)

The GIF is the Python agent (seed 0, 1,000 episodes) stopped after 1, 15, 40 and 1,000 episodes. Each cell's
four triangles are its Q-values for Up, Down, Left and Right (red below 0, blue above), and the arrows are the
greedy actions. After 1 episode the greedy agent tries to leave the grid at S on every step. After 15 it walks
in a loop. From episode 40 on it takes the 8-step shortest path.

Run it locally:

```bash
python -m http.server 8000 --directory docs        # then open http://localhost:8000
python -m rl_agent.gridworld_demo                  # the Python agent, replayed in the terminal
python -m rl_agent.gridworld_demo --gif results/gridworld/greedy_agent.gif   # regenerate the GIF
```

### Environment, agent and evaluation

```
S . . . .     S  start (0, 0)               reward per step
. # . . .     G  goal (4, 4)                  +10  move onto the goal (the episode ends)
. . . # .     #  obstacles (1,1) (2,3) (3,1)   -1  any other valid move
. # . . .                                      -5  bump into an obstacle (the agent stays put)
. . . . G                                      -5  try to leave the grid (the agent stays put)
```

| | |
|---|---|
| state | the agent's cell, `Discrete(25)`: index row x 5 + col, row 0 at the top |
| actions | `Discrete(4)`: 0 Up, 1 Down, 2 Left, 3 Right |
| episode end | reaching the goal (`terminated`) or 50 steps (`truncated`). The env is registered with `max_episode_steps=50`, so `gym.make` adds the `TimeLimit` wrapper. |
| best possible episode | 8 moves, return 7 x (-1) + 10 = **+3** |

The move onto the goal earns +10 in place of the -1. Counting it as -1 + 10 instead would lower every return
by 1 and change nothing else.

**Agent.** A 25 x 4 table of action values Q(s, a), initialised to 0. After every step it applies the
Q-learning update Q(s, a) += alpha (r + gamma max Q(s', .) - Q(s, a)), with alpha 0.1 and gamma 0.99. The
bootstrap term is dropped when the step reached the goal and kept when the 50-step limit cut the episode
short (the same terminated vs truncated rule as the DQN agents below). It acts epsilon-greedily. Epsilon
decays linearly from 1.0 to 0.01 over the first half of the training episodes, and ties between equal
Q-values break at random. Every reward is negative except the goal's, so an all-zero table is optimistic:
untried actions look better than tried ones, which pushes the agent to explore.

**Evaluation.**

* After every training episode the greedy policy (epsilon 0) is rolled out once from (0, 0) and its step
  count is recorded. The env is deterministic, so one rollout is exact. A policy that never reaches the goal
  is cut off at 50 steps.
* After training, the greedy policy is also rolled out from every one of the 21 free cells and compared with
  the shortest path found by breadth-first search. Each cell's greedy action is checked against the true
  optimal values Q*, computed by value iteration on the known model. Q* is only used for this check; the
  agent never sees it.

### Results: 500 to 5,000 episodes (10 seeds each, Apple M4 CPU)

Each cell shows the mean over seeds 0-9 (ranges for every row are in `results/gridworld/summary.md`).

| episodes | 500 | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 |
|---|---|---|---|---|---|---|
| epsilon decays over episodes | 1-250 | 1-500 | 1-1,000 | 1-1,500 | 1-2,000 | 1-2,500 |
| greedy run from (0, 0) after training | 8 steps, +3 | 8 steps, +3 | 8 steps, +3 | 8 steps, +3 | 8 steps, +3 | 8 steps, +3 |
| seeds that reach the goal on a shortest path | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| greedy path from (0, 0) optimal from episode (range) | 40 (25-58) | 34 (26-40) | 39 (30-51) | 38 (28-61) | 38 (27-61) | 42 (25-61) |
| 100-episode moving average first >= +2.5 | 319 | 559 | 1,041 | 1,524 | 2,006 | 2,506 |
| mean episode reward, last 100 episodes | +2.81 | +2.77 | +2.82 | +2.81 | +2.84 | +2.85 |
| mean episode reward, all episodes | -13.4 | -13.1 | -13.1 | -13.1 | -13.2 | -13.2 |
| seeds with a shortest-path move in all 21 cells | 9/10 | 9/10 | **10/10** | 10/10 | 10/10 | 10/10 |
| mean abs error of max Q vs V* (21 cells) | 1.7 | 0.38 | 0.014 | 0.0056 | 0.000048 | 0.0000016 |
| same, worst seed | 2.2 | 0.93 | 0.066 | 0.046 | 0.00027 | 0.000012 |
| training time per run | 39 ms | 79 ms | 159 ms | 241 ms | 322 ms | 404 ms |

Six budgets are too many to tell apart by color in one chart, so each figure has one panel per budget on
shared axes.

**Reward per episode** (the total, or cumulative, reward collected in each training episode) and its
100-episode moving average, seed 0. Each panel's x-axis spans its own budget:

![Reward per training episode](results/gridworld/rewards_per_episode.png)

**100-episode moving average**, mean of the 10 seeds with their range shaded. Each panel shows its budget in
blue and the other five in gray:

![100-episode moving average](results/gridworld/moving_average.png)

**Steps to reach the goal during evaluation**, from the greedy rollout after each training episode, for every
seed (thin) and their mean (bold):

![Evaluation steps](results/gridworld/eval_steps.png)

**Learned policies.** Each budget's worst seed (fewest optimal cells, then largest value error), next to the
optimum. The number in each cell is max Q(s, a):

![Learned policies](results/gridworld/policies.png)

What the numbers say:

* **Every budget learns the optimal route.** All 60 runs end with a greedy policy that walks from (0, 0) to
  the goal in 8 steps for +3, the best possible return. The route is found early: the greedy path from the
  start is optimal from episode 25 to 61 in every run, well before epsilon finishes decaying, and it stays
  optimal for the rest of training. A bigger budget does not find it sooner.
* **The moving average follows the exploration schedule, not the budget.** Epsilon decays over the first half
  of each budget, and the 100-episode moving average first reaches +2.5 just after that point (episode 319,
  559, 1,041, 1,524, 2,006 and 2,506 on average). It then levels off at about +2.8 rather than +3, because
  epsilon stays at 0.01 and an occasional random step bumps a wall. Each budget spends the same share of its
  episodes exploring, so each averages about -13 per episode over the whole run.
* **The longer runs learn a better Q-table away from the route, up to 2,000 episodes.** At 500 and 1,000
  episodes, one seed in ten points the wrong way in one cell: (1, 0) says Up instead of Down. From there it
  still reaches the goal, in 9 moves instead of 7. From 2,000 episodes on, every seed picks a shortest-path
  move in all 21 cells. On the route itself the values are exact in every run (error below 1e-10 at the start
  cell).
* **Past 2,000 episodes the extra training changes no decision.** 3,000 to 5,000 episodes keep shrinking the
  error between the learned values and the true optimum Q*, from 0.014 to 0.0056, 0.000048 and 0.0000016.
  At 2,000 a few off-route cells are still off by up to 0.9, but never enough to change which action is best.
  By 5,000 every cell on every seed is within 0.00024 of value iteration. The policy was already optimal
  everywhere at 2,000, though, so the agent behaves identically while training takes 1.5 to 2.5 times as long.
  For this grid, 2,000 episodes is the smallest budget that is optimal from every cell on every seed.
* **The gain comes from exploring longer, not from more episodes as such.** In an ablation, epsilon decays
  over the first 250 episodes for every budget. With the same seed, each longer run then repeats the
  500-episode run exactly for its first 500 episodes and adds only near-greedy episodes after it. Those raise
  the average reward over the run, but the Q-table barely improves, and seed 8's wrong cell is still wrong
  after 5,000 episodes. An agent that follows its route almost never visits the cells off it:

  | epsilon decays over episodes 1-250 for every budget | 500 | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 |
  |---|---|---|---|---|---|---|
  | mean episode reward, all episodes | -13.4 | -5.3 | -1.2 | +0.1 | +0.8 | +1.2 |
  | seeds with a shortest-path move in all 21 cells | 9/10 | 9/10 | 9/10 | 9/10 | 9/10 | 9/10 |
  | mean abs error of max Q vs V* | 1.7 | 1.6 | 1.5 | 1.5 | 1.4 | 1.3 |

Full tables for both schedules: `results/gridworld/summary.md`. Per-episode records are in
`results/gridworld/curves.npz` and the learned Q-tables in `results/gridworld/q_tables.npz`.

**Very short training (10 to 50 episodes).** With so few episodes, epsilon reaches 0.01 after only 5 to 25
of them, before the agent has explored the grid. A greedy agent that fails usually circles through a loop of
2 to 6 cells until the 50-step limit; a few keep walking into a wall. Same settings, 10 seeds each (`results/gridworld/short/summary.md`):

| episodes | 10 | 20 | 30 | 50 |
|---|---|---|---|---|
| seeds whose greedy agent reaches the goal from (0, 0) | 0/10 | 0/10 | 3/10 | 4/10 |
| cells where the greedy action is a shortest-path move (of 21) | 12.5 | 15.4 | 17.0 | 19.6 |
| seeds with a shortest-path move in all 21 cells | 0/10 | 0/10 | 0/10 | 2/10 |
| mean episode reward, all episodes | -51.5 | -38.5 | -33.1 | -26.0 |
| mean abs error of max Q vs V* | 6.7 | 6.7 | 6.5 | 5.9 |

The seeds that do reach the goal take the 8-step path. Exploring longer helps here too: with epsilon decaying
over 250 episodes instead, all 10 seeds reach the goal after 50 episodes. Reproduce with
`python -m rl_agent.gridworld_experiment --budgets 10 20 30 50 --out results/gridworld/short`.

Reproduce (about 30 s for 6 budgets x 10 seeds plus the ablation, then the figures):

```bash
python -m rl_agent.gridworld_experiment
python -m rl_agent.q_learning --episodes 1000      # one run: prints its greedy path and the policy grid
```

```
greedy run from (0, 0): 8 steps, return +3, reached the goal
path: (0,0) -> (0,1) -> (0,2) -> (1,2) -> (2,2) -> (3,2) -> (3,3) -> (3,4) -> (4,4)
greedy action is a shortest-path move in 21/21 cells; shortest path from 21/21 start cells

policy (^=Up, v=Down, <=Left, >=Right)
> > v v v
v # v > v
> > v # v
v # > > v
> > > > G
```

| RL concept | Where it is in the code |
|---|---|
| environment | `GridWorldEnv(gym.Env)` with `reset()`, `step()` and an `"ansi"` `render()`; registered as `GridWorld-v0` and passes `gymnasium.utils.env_checker.check_env` |
| state | `observation_space = Discrete(25)`; the observation is the cell index |
| action | `action_space = Discrete(4)`, moves in `ACTION_DELTAS` |
| reward | `GridWorldEnv.transition`: +10 goal, -1 move, -5 obstacle, -5 off the grid |
| policy | epsilon-greedy over the Q-table while training (`QLearningAgent.act`), greedy for evaluation (`QLearningAgent.greedy`) |
| Q-learning | `QLearningAgent.update` |
| episode end | `terminated` at the goal, `truncated` by `TimeLimit` at 50 steps |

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

CartPole-v1 caps episodes at 500 steps and counts as solved at an average of 475.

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
python -m rl_agent.q_learning --episodes 500                  # tabular Q-learning on the grid world
python -m rl_agent.gridworld_experiment                       # 500 to 5,000 episodes (about 30 s)
python -m rl_agent.gridworld_demo                             # watch the grid-world agent in the terminal
python -m http.server 8000 --directory docs                   # the browser demo at http://localhost:8000
pytest -q
```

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
  gridworld.py     GridWorldEnv (5 x 5, registered as GridWorld-v0), BFS shortest paths, value iteration
  q_learning.py    QLearningAgent (tabular, epsilon-greedy), training loop, greedy evaluation
  gridworld_experiment.py  500 to 5,000 episodes x 10 seeds + ablation, summary tables
  gridworld_plots.py       reward, moving-average, evaluation-steps and policy figures
  gridworld_demo.py        replay the greedy agent in the terminal or as a GIF
docs/                  the browser demo (GitHub Pages): gridworld.js is the env + agent port, app.js the page
tests/test_agent.py  buffer, epsilon, terminated vs truncated targets, n-step returns, dueling head,
                     space checks, DQN and PPO train/save/load
tests/test_gridworld.py  env checker, every reward case, 50-step truncation, planners, Q update,
                         epsilon schedules, training reaches the 8-step path, save/load
tests/test_web_demo.py   runs docs/gridworld.js under Node.js and checks it against the Python env and agent
results/cartpole/      CartPole benchmark (checkpoints, metrics, plots, summary)
results/lunarlander/   LunarLander benchmark, comparison plot, GIFs
results/gridworld/     grid-world comparison (summary, per-episode curves, Q-tables, figures)
```
