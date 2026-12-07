"""Record one episode of a trained agent (or the random baseline) as an animated GIF.

    python -m rl_agent.record results/lunarlander/ppo/seed0/best.pt --out landing.gif
    python -m rl_agent.record --random --env LunarLander-v3 --out random.gif

Frames come from ``render_mode="rgb_array"``, so no window opens.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from rl_agent.envs import make_env
from rl_agent.registry import load_agent
from rl_agent.train import FINAL_EVAL_SEED


def record(
    out: str | Path,
    checkpoint: str | Path | None = None,
    env_id: str | None = None,
    seed: int = FINAL_EVAL_SEED,
    scale: float = 0.5,
    frame_skip: int = 2,
) -> tuple[float, int]:
    """Save a GIF of one greedy episode. Returns (episode return, episode length)."""
    if checkpoint is not None and env_id is None:
        env_id = torch.load(checkpoint, weights_only=True).get("env_id", "CartPole-v1")
    env = make_env(env_id or "CartPole-v1", render_mode="rgb_array")
    if checkpoint is None:
        env.action_space.seed(seed)
        policy = lambda _obs: env.action_space.sample()  # noqa: E731
    else:
        agent = load_agent(checkpoint, env)
        policy = lambda o: agent.act(o, greedy=True)  # noqa: E731

    obs, _info = env.reset(seed=seed)
    frames, total, steps, episode_over = [env.render()], 0.0, 0, False
    while not episode_over:
        obs, reward, terminated, truncated, _info = env.step(policy(obs))
        total += float(reward)
        steps += 1
        episode_over = terminated or truncated
        if steps % frame_skip == 0 or episode_over:
            frames.append(env.render())
    fps = env.metadata.get("render_fps", 50)
    env.close()

    h, w = frames[0].shape[:2]
    size = (int(w * scale), int(h * scale))
    images = [Image.fromarray(f).resize(size, Image.LANCZOS) for f in frames]
    images += [images[-1]] * 25  # hold the last frame so the outcome is visible
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:], duration=int(1000 * frame_skip / fps), loop=0, optimize=True)
    return total, steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", nargs="?", default=None)
    parser.add_argument("--random", action="store_true", help="record the random-action baseline instead")
    parser.add_argument("--env", default=None, help="defaults to the env stored in the checkpoint")
    parser.add_argument("--seed", type=int, default=FINAL_EVAL_SEED)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if (args.checkpoint is None) != args.random:
        parser.error("pass a checkpoint, or --random")
    total, steps = record(args.out, None if args.random else args.checkpoint, args.env, args.seed)
    print(f"wrote {args.out}: return {total:.1f} over {steps} steps")


if __name__ == "__main__":
    main()
