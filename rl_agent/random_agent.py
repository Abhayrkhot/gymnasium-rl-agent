"""The "Your First RL Program" loop from the Gymnasium Basic Usage page.

The agent picks ``env.action_space.sample()`` every step. This is the baseline
the DQN agent has to beat.

    python -m rl_agent.random_agent                 # 100 episodes, prints stats
    python -m rl_agent.random_agent --render        # one episode in a window
"""

from __future__ import annotations

import argparse
import json

from rl_agent.envs import make_env, run_episodes, summarize


def random_baseline(env_id: str = "CartPole-v1", n_episodes: int = 100, seed: int = 10_000) -> dict:
    env = make_env(env_id)
    env.action_space.seed(seed)
    returns = run_episodes(env, lambda _obs: env.action_space.sample(), n_episodes, seed)
    env.close()
    return summarize(returns)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--render", action="store_true", help="watch one episode in a window")
    args = parser.parse_args()

    if args.render:
        env = make_env(args.env, render_mode="human")
        observation, info = env.reset(seed=args.seed)
        print(f"Starting observation: {observation}")
        print(f"Action space: {env.action_space}")
        print(f"Observation space: {env.observation_space}")
        episode_over, total_reward = False, 0.0
        while not episode_over:
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            episode_over = terminated or truncated
        print(f"Episode finished! Total reward: {total_reward}")
        env.close()
        return

    print(json.dumps({"env": args.env, "policy": "random", **random_baseline(args.env, args.episodes, args.seed)}, indent=2))


if __name__ == "__main__":
    main()
