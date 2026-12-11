"""Record one complete Space Invaders game (greedy policy or random)."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.environment import make_env
from scripts.model import QNetwork


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/spaceinvaders_dqn/latest.pt"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/spaceinvaders_dqn/gameplay.mp4"),
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--random",
        action="store_true",
        help="Record a uniformly random policy instead of a checkpoint.",
    )
    args = parser.parse_args()
    if not args.random and not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    return args


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )

    import json

    network = None
    config_path = None
    if args.random:
        title = "SPACE INVADERS  |  RANDOM POLICY"
    else:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        network = QNetwork(
            int(checkpoint["action_count"]),
            dueling=checkpoint.get("algorithm") in ("dueling-dqn", "d3qn"),
        ).to(device)
        network.load_state_dict(checkpoint["online_state_dict"])
        network.eval()
        algorithm = str(checkpoint.get("algorithm", "dqn")).upper()
        title = f"SPACE INVADERS  |  {algorithm.replace('-', ' ')}"
        config_path = args.checkpoint.parent / "config.json"
    raw_frames: list[np.ndarray] = []
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path and config_path.exists() else {}
    env = make_env(
        args.seed,
        render_mode="rgb_array",
        raw_frame_callback=raw_frames.append,
        max_pool=not config.get("no_max_pool", False),
    )

    fps = 60
    width, height = 640, 840
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        env.close()
        raise RuntimeError(
            "Could not open the MP4 video writer. Check that OpenCV's mp4v encoder is available."
        )

    observation, _ = env.reset(seed=args.seed)
    raw_frames.clear()
    frames_written = 0
    score = 0.0
    lives = env.unwrapped.ale.lives()
    game_over = False
    time_limit_reached = False
    action_rng = np.random.default_rng(args.seed)
    try:
        while not game_over:
            if network is None:
                action = int(action_rng.integers(env.action_space.n))
            else:
                with torch.no_grad():
                    state = (
                        torch.as_tensor(np.asarray(observation), device=device)
                        .unsqueeze(0)
                        .float()
                        .div_(255.0)
                    )
                    action = int(network(state).argmax(dim=1).item())

            observation, reward, terminated, truncated, _ = env.step(action)
            if not raw_frames:
                raise RuntimeError("No raw Atari frames were captured for this action.")
            score += float(reward)
            lives = env.unwrapped.ale.lives()
            game_over = terminated or truncated or lives <= 0
            time_limit_reached = time_limit_reached or truncated

            for raw_frame in raw_frames:
                frame = cv2.resize(
                    raw_frame,
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                cv2.putText(
                    frame,
                    title,
                    (16, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"Score {int(score)}   Lives {lives}",
                    (16, height - 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                writer.write(frame)
                frames_written += 1
            raw_frames.clear()

    finally:
        writer.release()
        env.close()

    if not game_over:
        raise RuntimeError("Recording stopped before the player's lives were exhausted.")
    if time_limit_reached and lives > 0:
        print("The recording ended at the environment time limit.")
    print(
        f"Recorded {frames_written} frames at {fps} fps "
        f"({frames_written / fps:.1f} seconds)."
    )
    print(f"Final score: {score:.0f}; lives remaining: {lives}.")
    print(f"Video saved to: {args.output}")


if __name__ == "__main__":
    main()
