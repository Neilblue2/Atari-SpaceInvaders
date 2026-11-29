from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .metrics import EvaluationResult
from .model import QNetwork


ARCHIVE_CHECKPOINT_INTERVAL = 5_000_000


def save_checkpoint(
    path: Path,
    online: QNetwork,
    target: QNetwork,
    optimizer: torch.optim.Optimizer,
    step: int,
    action_count: int,
    algorithm: str,
    evaluation: dict[str, float | int] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "step": step,
        "action_count": action_count,
        "algorithm": algorithm,
        "online_state_dict": online.state_dict(),
        "target_state_dict": target.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if evaluation is not None:
        checkpoint["evaluation"] = evaluation
    torch.save(checkpoint, path)


def save_periodic_checkpoints(
    output_dir: Path,
    online: QNetwork,
    target: QNetwork,
    optimizer: torch.optim.Optimizer,
    step: int,
    action_count: int,
    algorithm: str,
    checkpoint_interval: int,
) -> None:
    if step % checkpoint_interval == 0:
        save_checkpoint(
            output_dir / "latest.pt",
            online,
            target,
            optimizer,
            step,
            action_count,
            algorithm,
        )
    if step % ARCHIVE_CHECKPOINT_INTERVAL == 0:
        archive_path = output_dir / f"checkpoint_{step}.pt"
        save_checkpoint(
            archive_path,
            online,
            target,
            optimizer,
            step,
            action_count,
            algorithm,
        )
        print(f"Saved archive checkpoint: {archive_path}")


def validate_best_checkpoint(
    path: Path,
    algorithm: str,
    eval_episodes: int,
    eval_seed: int,
) -> float:
    if not path.exists():
        return float("-inf")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("algorithm", "dqn") != algorithm:
        raise ValueError(f"Best checkpoint algorithm does not match {algorithm!r}.")
    evaluation = checkpoint.get("evaluation")
    if evaluation is None:
        return float("-inf")
    if (
        evaluation["episodes"] != eval_episodes
        or evaluation["seed"] != eval_seed
    ):
        raise ValueError(
            "The existing best.pt was selected with a different evaluation "
            "episode count or seed. Use a new --output-dir for a fair comparison."
        )
    return float(evaluation["mean_return"])


def update_best_checkpoint(
    path: Path,
    online: QNetwork,
    target: QNetwork,
    optimizer: torch.optim.Optimizer,
    step: int,
    action_count: int,
    algorithm: str,
    results: list[EvaluationResult],
    eval_seed: int,
) -> tuple[bool, float]:
    mean_return = float(np.mean([result.score for result in results]))
    best_return = validate_best_checkpoint(
        path,
        algorithm,
        eval_episodes=len(results),
        eval_seed=eval_seed,
    )
    if mean_return <= best_return:
        return False, best_return

    save_checkpoint(
        path,
        online,
        target,
        optimizer,
        step,
        action_count,
        algorithm,
        evaluation={
            "mean_return": mean_return,
            "mean_max_wave": float(np.mean([result.max_wave for result in results])),
            "episodes": len(results),
            "seed": eval_seed,
        },
    )
    return True, mean_return
