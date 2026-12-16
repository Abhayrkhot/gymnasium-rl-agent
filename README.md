# gymnasium-rl-agent

Two reinforcement learning assignments built on the [Gymnasium](https://gymnasium.farama.org/) API. Each part
is a folder of its own, with its code, tests, saved results and requirements.

| | Assignment | What is in it |
|---|---|---|
| **[Part 1](part1/)** | Go through Gymnasium's Basic Usage guide and build a first RL agent | Double DQN scores 500 of 500 on CartPole-v1. Double DQN, a Dueling 3-step DQN and PPO all solve LunarLander-v3 (9 of 9 runs). |
| **[Part 2](part2/)** | On top of Part 1: a Q-learning agent for a 5 x 5 grid world | Custom `GridWorld-v0` environment; 500, 1,000 and 2,000 episodes compared (plus 10 to 5,000), with the three required plots. **[Live demo](https://abhayrkhot.github.io/gymnasium-rl-agent/)** |

## Run it

Part 1 needs PyTorch; Part 2 does not. One environment made from `part1/requirements.txt` runs both.

```bash
cd part1
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                          # 10 tests
python -m rl_agent.train           # Double DQN on CartPole-v1, about 25 s
```

```bash
cd part2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                          # 34 tests (the browser-demo checks need Node.js)
python -m rl_agent.q_learning --episodes 1000
```

## Layout

```
part1/   Part 1: CartPole and LunarLander. rl_agent/ (DQN, PPO, training), tests/, results/
part2/   Part 2: the grid world. rl_agent/ (environment, Q-learning, experiments, plots), tests/, results/,
         docs/ (the live demo)
.github/workflows/pages.yml   publishes part2/docs to GitHub Pages on every push that changes it
```
