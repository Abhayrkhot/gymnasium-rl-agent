# Part 2: grid world Q-learning

The second assignment, built on top of Part 1: a 5 x 5 grid world where an agent learns by trial and error
to get from (0, 0) to (4, 4) without stepping onto three obstacles. It is a custom Gymnasium environment
(`GridWorld-v0`, `rl_agent/gridworld.py`) with the same `reset()` / `step()` API as Part 1, and a tabular
Q-learning agent (`rl_agent/q_learning.py`). The agent is trained with 500, 1,000 and 2,000 episodes as the
assignment asks (plus 10 to 50 and 3,000 to 5,000 for comparison), and the runs are compared below.

**[Live demo](https://abhayrkhot.github.io/gymnasium-rl-agent/)**: train it in your browser and watch it learn.

Every command below runs from this folder: `cd part2`. Part 2 does not need PyTorch.

## Live demo

**[Open the interactive demo](https://abhayrkhot.github.io/gymnasium-rl-agent/)**. It trains the agent in your browser. Pick 10 to 5,000
episodes and a seed, press Train, and watch the Q-table fill in while the three required plots update live:

1. cumulative reward per episode,
2. moving average reward over 100 episodes,
3. steps to reach the goal during evaluation (a greedy run from S after every episode).

Below them, a log shows what happened in every episode as it finishes: its steps, total reward, whether it
reached G or was cut off at 50 steps, obstacle hits, off-grid moves, epsilon, the 100-episode average and the
greedy test. The top row follows the episode in progress step by step, and **Download CSV** saves the whole
log. Hover over any chart for that episode's details, and click any cell to watch the greedy agent walk from
there. The page (`docs/`) is a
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

## Environment, agent and evaluation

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

## Results: 500 to 5,000 episodes (10 seeds each, Apple M4 CPU)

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


## Quick start

```bash
cd part2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m rl_agent.q_learning --episodes 500                  # one training run, prints its path and policy
python -m rl_agent.gridworld_demo                             # watch the trained agent in the terminal
python -m http.server 8000 --directory docs                   # the browser demo at http://localhost:8000
pytest -q                                                     # 34 tests; the 14 demo tests need Node.js
```

`python -m rl_agent.gridworld_experiment` (the reproduce command above) rewrites `results/gridworld/` with
the same numbers, since every run is seeded.

## Layout

```
part2/
  rl_agent/
    gridworld.py             GridWorldEnv (5 x 5, registered as GridWorld-v0), BFS shortest paths, value iteration
    q_learning.py            QLearningAgent (tabular, epsilon-greedy), training loop, greedy evaluation
    gridworld_experiment.py  budgets x 10 seeds + ablation, summary tables
    gridworld_plots.py       reward, moving-average, evaluation-steps and policy figures
    gridworld_demo.py        replay the greedy agent in the terminal or as a GIF
    plot_style.py            shared plot colours and the moving average
  docs/                  the browser demo (GitHub Pages): gridworld.js is the env + agent port, app.js the page
  tests/test_gridworld.py  env checker, every reward case, 50-step truncation, planners, Q update,
                           epsilon schedules, training reaches the 8-step path, save/load
  tests/test_web_demo.py   runs docs/gridworld.js under Node.js and checks it against the Python env and agent
  results/gridworld/       500 to 5,000 episodes: summary, per-episode curves, Q-tables, figures
  results/gridworld/short/ 10 to 50 episodes, same layout
```
