"""Count successful dodges made by a trained agent.

Runs a checkpoint greedily through the eval environment and counts how often the
DodgeDetector reports a dodge, plus how many lives it loses. This measures
whether the dodge signal fires for a reasonably-skilled policy, and how sparse
it is relative to deaths.

Usage:
    python -m scripts.count_dodges --checkpoint runs/experiments/Abl-5a/seed_0/latest.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.danger import DodgeDetector, player_pixel_x
from scripts.environment import make_env
from scripts.model import QNetwork


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--required-aligned", type=int, default=1)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )

    checkpoint = torch.load(
        args.checkpoint, map_location=device, weights_only=False
    )
    network = QNetwork(
        int(checkpoint["action_count"]),
        dueling=checkpoint.get("algorithm") in ("dueling-dqn", "d3qn"),
    ).to(device)
    network.load_state_dict(checkpoint["online_state_dict"])
    network.eval()

    env = make_env(args.seed, max_pool=True)
    rng = np.random.default_rng(args.seed)
    detector = DodgeDetector(bonus=1.0, required_aligned=args.required_aligned)

    total_dodges = 0
    total_deaths = 0
    total_steps = 0
    per_episode = []

    for episode in range(args.episodes):
        observation, _ = env.reset(seed=args.seed + episode)
        detector.reset()
        previous_lives = env.unwrapped.ale.lives()
        dodges = 0
        deaths = 0
        length = 0

        while True:
            if rng.random() < args.epsilon:
                action = int(rng.integers(env.action_space.n))
            else:
                with torch.no_grad():
                    tensor = torch.as_tensor(observation, device=device).unsqueeze(0).float().div_(255.0)
                    action = int(network(tensor).argmax(dim=1).item())
            observation, reward, terminated, truncated, _ = env.step(action)
            length += 1

            player_x = player_pixel_x(env.unwrapped.ale.getRAM())
            dodge_reward = detector.step(env.unwrapped.ale, player_x)
            if dodge_reward > 0:
                dodges += 1

            lives = env.unwrapped.ale.lives()
            if lives < previous_lives:
                deaths += 1
            previous_lives = lives

            if terminated or truncated:
                break

        total_dodges += dodges
        total_deaths += deaths
        total_steps += length
        per_episode.append((dodges, deaths, length))

    env.close()

    print(f"\n=== dodge frequency ({args.checkpoint.name}) ===")
    print(f"episodes={args.episodes}  required_aligned={args.required_aligned}")
    print(f"total dodges={total_dodges}  deaths={total_deaths}  steps={total_steps}")
    print(f"dodges/death = {total_dodges / max(total_deaths, 1):.2f}")
    print(f"dodges/1000 steps = {total_dodges / max(total_steps, 1) * 1000:.2f}")
    print(f"deaths/1000 steps = {total_deaths / max(total_steps, 1) * 1000:.2f}")
    print("\nper-episode (dodges, deaths, length):")
    for episode, (d, dd, length) in enumerate(per_episode):
        print(f"  ep {episode:2d}: dodges={d:2d} deaths={dd} length={length}")


if __name__ == "__main__":
    main()
