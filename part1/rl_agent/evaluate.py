"""Evaluate a trained DQN or PPO checkpoint with a greedy policy (no exploration, no learning).

    python -m rl_agent.evaluate results/cartpole/seed0/best.pt
    python -m rl_agent.evaluate results/cartpole/seed0/best.pt --render --episodes 3
"""

from __future__ import annotations

import argparse
import json

import torch

from rl_agent.envs import make_env, run_episodes, summarize
from rl_agent.registry import load_agent
from rl_agent.train import FINAL_EVAL_SEED


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--env", default=None, help="defaults to the env stored in the checkpoint")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=FINAL_EVAL_SEED)
    parser.add_argument("--render", action="store_true", help="watch the agent in a window")
    args = parser.parse_args()

    env_id = args.env or torch.load(args.checkpoint, weights_only=True).get("env_id", "CartPole-v1")
    env = make_env(env_id, render_mode="human" if args.render else None)
    agent = load_agent(args.checkpoint, env)
    returns = run_episodes(env, lambda o: agent.act(o, greedy=True), args.episodes, args.seed)
    env.close()
    print(json.dumps({"env": env_id, "policy": f"{agent.algo}-greedy", **summarize(returns)}, indent=2))


if __name__ == "__main__":
    main()
