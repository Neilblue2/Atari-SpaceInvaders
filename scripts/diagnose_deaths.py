"""Diagnose Space Invaders life-loss causes for a trained checkpoint.

For each life lost during greedy evaluation, this script records the pixel gap
between the alien block's lowest row and the player's row, plus whether the wave
reset on the following step (invaders_left jumped back up). A small gap or a
wave reset indicates an invasion; otherwise the ship was hit by enemy fire.

Usage:
    python scripts/diagnose_deaths.py --checkpoint runs/experiments/Abl-5a/seed_0/latest.pt \
        --episodes 40 --seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.environment import make_env
from scripts.model import QNetwork


def _detect_rows(grayscale: np.ndarray) -> tuple[int, int]:
    """Return (alien_block_lowest_row, player_row) in ALE screen coordinates."""
    mask = (grayscale > 100).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    alien_lowest = -1
    player_row = -1
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if 4 <= w <= 14 and 4 <= h <= 14 and area >= 8 and y < 160:
            alien_lowest = max(alien_lowest, int(y + h))
        elif 8 <= w <= 32 and 4 <= h <= 16 and y > 165:
            player_row = int(y)
    return alien_lowest, player_row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epsilon", type=float, default=0.05)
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
    grayscale = np.empty((210, 160), dtype=np.uint8)

    deaths = []
    for episode in range(args.episodes):
        observation, _ = env.reset(seed=args.seed + episode)
        previous_lives = env.unwrapped.ale.lives()
        previous_invaders = int(env.unwrapped.ale.getRAM()[17])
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
            lives = env.unwrapped.ale.lives()
            invaders = int(env.unwrapped.ale.getRAM()[17])
            if lives < previous_lives:
                env.unwrapped.ale.getScreenGrayscale(grayscale)
                alien_lowest, player_row = _detect_rows(grayscale)
                deaths.append(
                    {
                        "episode": episode,
                        "step": length,
                        "lives_before": previous_lives,
                        "invaders_before": previous_invaders,
                        "invaders_after": invaders,
                        "alien_lowest_row": alien_lowest,
                        "player_row": player_row,
                        "gap": player_row - alien_lowest,
                    }
                )
            previous_lives = lives
            previous_invaders = invaders
            if terminated or truncated:
                break
    env.close()

    if not deaths:
        print("No life losses observed.")
        return

    gaps = np.array([d["gap"] for d in deaths], dtype=float)
    reset = np.array(
        [d["invaders_after"] > d["invaders_before"] for d in deaths]
    )
    # An invasion both brings the aliens to the player's row (small gap) and
    # resets the wave (invaders_left jumps back up). Enemy fire leaves the wave
    # running (no reset) and the aliens still high.
    classified = []
    for d, g, r in zip(deaths, gaps, reset):
        if r and d["invaders_after"] >= 36:
            cause = "invasion"
        elif r:
            cause = "invasion (partial reset)"
        elif g <= 25:
            cause = "invasion (low gap)"
        else:
            cause = "enemy fire"
        classified.append((cause, d, g, r))

    from collections import Counter

    counts = Counter(c for c, *_ in classified)
    print(f"\n=== {args.checkpoint} ===")
    print(f"episodes={args.episodes}  total deaths={len(deaths)}")
    print(f"cause distribution: {dict(counts)}")
    print(f"gap stats: min={gaps.min():.0f} median={np.median(gaps):.0f} "
          f"mean={gaps.mean():.0f} max={gaps.max():.0f}")
    print(f"wave-reset deaths: {int(reset.sum())}/{len(deaths)}")
    print("\nsample deaths (first 15):")
    for cause, d, g, r in classified[:15]:
        print(f"  {cause:>22} gap={g:5.0f} invaders {d['invaders_before']}->"
              f"{d['invaders_after']} lives {d['lives_before']}->"
              f"{d['lives_before']-1}")

    out = args.checkpoint.with_name(
        args.checkpoint.stem + "_deaths.json"
    )
    out.write_text(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "episodes": args.episodes,
                "deaths": deaths,
                "gap_stats": {
                    "min": float(gaps.min()),
                    "median": float(np.median(gaps)),
                    "mean": float(gaps.mean()),
                    "max": float(gaps.max()),
                },
                "wave_reset_count": int(reset.sum()),
                "causes": {c: n for c, n in counts.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved raw deaths to {out}")


if __name__ == "__main__":
    main()
