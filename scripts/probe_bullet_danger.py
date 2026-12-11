"""Feasibility probe for bullet-danger potential-based reward shaping.

Answers four questions before committing to a full implementation:

  1. Can enemy bullets (descending thin vertical lines) be detected reliably?
  2. Can they be separated from the player's ascending bullet by direction?
  3. Does a "bullet in the player's column" danger signal behave sensibly?
  4. Does the shaping term ``F = danger - gamma * danger'`` have the expected
     sign (positive on a dodge, negative when a threat appears)?

Runs a trained checkpoint through the eval environment (frame_skip=4) so the
detection sees exactly what a RewardTransform wrapper would see at agent-step
granularity.

Usage:
    python -m scripts.probe_bullet_danger --checkpoint runs/experiments/Abl-5a/seed_0/latest.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.environment import make_env
from scripts.model import QNetwork


def detect_entities(grayscale: np.ndarray):
    """Return (player_x, bullets, alien_lowest, player_row)."""
    mask = (grayscale > 100).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    player_x = None
    player_row = None
    alien_lowest = -1
    bullets = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        cx, cy = centroids[index]
        if 4 <= w <= 14 and 4 <= h <= 14 and area >= 8 and y < 160:
            alien_lowest = max(alien_lowest, int(y + h))
        elif w <= 2 and h >= 4 and 50 <= y <= 195:
            bullets.append((int(cx), int(y), int(y + h)))
        elif 8 <= w <= 32 and 4 <= h <= 16 and y > 165:
            if player_row is None or y > player_row:
                player_row = int(y)
                player_x = int(cx)
    return player_x, bullets, alien_lowest, player_row


def classify_direction(bullets, prev_bullets, alien_lowest):
    """Classify each bullet as 'enemy' (descending) or 'player' (ascending)."""
    enemy = []
    player = []
    for bx, by, bend in bullets:
        matches = [
            (px, py, pend) for (px, py, pend) in prev_bullets
            if abs(px - bx) <= 6
        ]
        if matches:
            # A bullet that moved down is an enemy bullet.
            closest = min(matches, key=lambda m: abs(m[1] - by))
            if by > closest[1]:
                enemy.append((bx, by, bend))
            elif by < closest[1]:
                player.append((bx, by, bend))
            else:
                enemy.append((bx, by, bend))  # stationary -> treat as enemy
        else:
            # New component: below the aliens it is enemy, near the player it is
            # the player's own bullet.
            if alien_lowest > 0 and by > alien_lowest:
                enemy.append((bx, by, bend))
            else:
                player.append((bx, by, bend))
    return enemy, player


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--column-radius", type=float, default=8.0)
    parser.add_argument("--gamma", type=float, default=0.99)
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

    # RAM[28] is the player's horizontal position (35 = one wall, 117 = the
    # other). Map it to the 160-wide pixel space the bullets live in. Measured
    # empirically: RAM 35 -> pixel ~89, RAM 61 -> pixel ~66.
    def player_x_from_ram() -> float:
        return 122.0 - 0.92 * int(env.unwrapped.ale.getRAM()[28])

    total_enemy = 0
    total_player = 0
    dodge_f = []
    threat_f = []
    danger_history = []
    death_danger = []
    prev_bullets = []

    for episode in range(args.episodes):
        observation, _ = env.reset(seed=args.seed + episode)
        previous_lives = env.unwrapped.ale.lives()
        prev_danger = 0.0
        recent_danger = []

        while True:
            if rng.random() < args.epsilon:
                action = int(rng.integers(env.action_space.n))
            else:
                with torch.no_grad():
                    tensor = torch.as_tensor(observation, device=device).unsqueeze(0).float().div_(255.0)
                    action = int(network(tensor).argmax(dim=1).item())
            observation, reward, terminated, truncated, _ = env.step(action)
            env.unwrapped.ale.getScreenGrayscale(grayscale)
            _, bullets, alien_lowest, _ = detect_entities(grayscale)
            enemy, player = classify_direction(bullets, prev_bullets, alien_lowest)
            prev_bullets = bullets

            total_enemy += len(enemy)
            total_player += len(player)

            player_x = player_x_from_ram()
            danger = 0.0
            for bx, by, bend in enemy:
                if abs(bx - player_x) <= args.column_radius:
                    danger = 1.0
                    break

            recent_danger.append(danger)
            # shaping term F = danger - gamma * danger_next (Phi = -danger)
            f_now = prev_danger - args.gamma * danger

            if danger < prev_danger:
                dodge_f.append(f_now)  # danger fell -> should be positive
            elif danger > prev_danger:
                threat_f.append(f_now)  # danger rose -> should be negative

            prev_danger = danger
            danger_history.append(danger)

            if env.unwrapped.ale.lives() < previous_lives:
                death_danger.append(list(recent_danger[-4:]))
                previous_lives = env.unwrapped.ale.lives()
                recent_danger = []

            if terminated or truncated:
                break
    env.close()

    danger_history = np.array(danger_history)
    dodge_f = np.array(dodge_f)
    threat_f = np.array(threat_f)
    death_danger = np.array([d[-1] if d else np.nan for d in death_danger])

    print(f"\n=== bullet-danger feasibility probe ({args.checkpoint.name}) ===")
    print(f"episodes={args.episodes}")
    print(f"\n1. bullet detection (per agent step classification):")
    print(f"   enemy bullets detected:  {total_enemy}")
    print(f"   player bullets detected: {total_player}")
    print(f"   enemy/(enemy+player) = {total_enemy / max(total_enemy + total_player, 1):.2f}")

    print(f"\n2. danger signal (bullet in player's {args.column_radius:.0f}px column):")
    print(f"   steps with danger=1: {int(danger_history.sum())} / {len(danger_history)} "
          f"({danger_history.mean() * 100:.1f}% of steps)")

    print(f"\n3. shaping term F = danger - gamma*danger' (Phi=-danger, beta=1):")
    if len(dodge_f):
        print(f"   dodge events (danger fell): n={len(dodge_f)}  mean F={dodge_f.mean():+.3f}  "
              f"frac F>0 = {(dodge_f > 0).mean():.2f}")
    else:
        print("   dodge events: none")
    if len(threat_f):
        print(f"   threat events (danger rose): n={len(threat_f)}  mean F={threat_f.mean():+.3f}  "
              f"frac F<0 = {(threat_f < 0).mean():.2f}")
    else:
        print("   threat events: none")

    print(f"\n4. danger before death:")
    print(f"   deaths={len(death_danger)}  danger-at-death-step mean={np.nanmean(death_danger):.2f} "
          f"(frac dangerous={np.nanmean(death_danger == 1.0):.2f})")
    # baseline danger overall, for comparison
    print(f"   overall danger rate = {danger_history.mean():.2f}")


if __name__ == "__main__":
    main()
