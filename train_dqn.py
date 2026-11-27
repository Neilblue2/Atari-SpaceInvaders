"""Train a convolutional DQN agent on Atari Space Invaders."""

from __future__ import annotations

import argparse
import csv
import os
import random
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import ale_py
import gymnasium as gym
import numpy as np
import torch
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
from torch import nn


OBSERVATION_SHAPE = (4, 84, 84)
ARCHIVE_CHECKPOINT_INTERVAL = 5_000_000
METRIC_FIELDS = (
    "step",
    "kind",
    "episode",
    "return",
    "length",
    "max_wave",
    "epsilon",
    "fps",
)


class QNetwork(nn.Module):
    def __init__(self, action_count: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.value = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, action_count),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.value(self.features(observations))


def _invader_pixel_count(frame: np.ndarray) -> int:
    if frame.shape != (210, 160, 3):
        raise ValueError(f"Expected an RGB Atari frame of shape (210, 160, 3), got {frame.shape}.")
    playfield = frame[25:140]
    return int(np.count_nonzero(np.any(playfield != 0, axis=2)))


@dataclass
class WaveTracker:
    wave: int = 1
    formation_pixels: int = 0
    empty_steps: int = 0
    lives: int | None = None

    def reset(self, frame: np.ndarray, lives: int) -> None:
        self.wave = 1
        self.formation_pixels = _invader_pixel_count(frame)
        self.empty_steps = 0
        self.lives = lives

    def update(self, frame: np.ndarray, lives: int, done: bool = False) -> None:
        if done:
            self.empty_steps = 0
            self.lives = lives
            return

        if self.lives is not None and lives < self.lives:
            self.empty_steps = 0
            self.lives = lives
            return
        self.lives = lives

        visible_pixels = _invader_pixel_count(frame)
        empty_threshold = max(80, int(self.formation_pixels * 0.08))
        if visible_pixels <= empty_threshold:
            self.empty_steps += 1
            return

        formation_threshold = max(500, int(self.formation_pixels * 0.55))
        if self.empty_steps >= 3 and visible_pixels >= formation_threshold:
            self.wave += 1
            self.formation_pixels = visible_pixels
        self.empty_steps = 0


@dataclass(frozen=True)
class EvaluationResult:
    score: float
    length: int
    max_wave: int


def _ensure_metrics_schema(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return

    with path.open("r", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        old_fields = reader.fieldnames
        if old_fields == list(METRIC_FIELDS):
            return
        if old_fields is None or not set(old_fields).issubset(METRIC_FIELDS):
            raise ValueError(f"Unexpected metrics CSV columns in {path}: {old_fields}")

    with tempfile.TemporaryDirectory(prefix=".metrics-migration-", dir=path.parent) as temp_dir:
        temporary_path = Path(temp_dir) / path.name
        with path.open("r", newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            with temporary_path.open("w", newline="", encoding="utf-8") as destination:
                writer = csv.DictWriter(destination, fieldnames=METRIC_FIELDS)
                writer.writeheader()
                for row in reader:
                    writer.writerow({field: row.get(field, "") or "" for field in METRIC_FIELDS})
        os.replace(temporary_path, path)


def _append_evaluation_results(
    path: Path,
    step: int,
    results: list[EvaluationResult],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ensure_metrics_schema(path)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=METRIC_FIELDS)
        if write_header:
            writer.writeheader()
        for episode, result in enumerate(results, start=1):
            writer.writerow(
                {
                    "step": step,
                    "kind": "eval",
                    "episode": episode,
                    "return": result.score,
                    "length": result.length,
                    "max_wave": result.max_wave,
                    "epsilon": 0.0,
                    "fps": "",
                }
            )


class RawFrameCapture(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        callback: Callable[[np.ndarray], None],
    ) -> None:
        super().__init__(env)
        self.callback = callback

    def step(self, action: int):
        result = self.env.step(action)
        frame = self.env.render()
        if frame is None:
            raise RuntimeError("The Atari environment did not return an RGB frame.")
        self.callback(np.asarray(frame).copy())
        return result


class SumTree:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("SumTree capacity must be positive.")
        self.capacity = capacity
        self.leaf_capacity = 1 << (capacity - 1).bit_length()
        self.tree = np.zeros(2 * self.leaf_capacity, dtype=np.float64)

    @property
    def total(self) -> float:
        return float(self.tree[1])

    def update(self, index: int, priority: float) -> None:
        if not 0 <= index < self.capacity:
            raise IndexError("SumTree index is outside its capacity.")
        if not np.isfinite(priority) or priority < 0:
            raise ValueError("SumTree priorities must be finite and non-negative.")

        node = self.leaf_capacity + index
        change = priority - self.tree[node]
        while node > 0:
            self.tree[node] += change
            node //= 2

    def get(self, mass: float) -> tuple[int, float]:
        if not np.isfinite(mass) or mass < 0 or mass >= self.total:
            raise ValueError("SumTree mass must be within the current total priority.")

        node = 1
        while node < self.leaf_capacity:
            left = 2 * node
            if mass < self.tree[left]:
                node = left
            else:
                mass -= self.tree[left]
                node = left + 1

        index = node - self.leaf_capacity
        if index >= self.capacity:
            raise RuntimeError("SumTree selected an unused leaf.")
        return index, float(self.tree[node])


class FrameReplayBuffer:
    """Replay buffer storing one image per step instead of duplicate frame stacks."""

    def __init__(
        self,
        capacity: int,
        seed: int,
        prioritized: bool = False,
        priority_alpha: float = 0.6,
    ) -> None:
        if capacity < 2:
            raise ValueError("Replay capacity must be at least 2.")
        if not np.isfinite(priority_alpha) or priority_alpha < 0:
            raise ValueError("Priority alpha must be finite and non-negative.")
        self.capacity = capacity
        self.frame_capacity = capacity + 4
        self.frames = np.empty((self.frame_capacity, 84, 84), dtype=np.uint8)
        self.frame_ids = np.full(self.frame_capacity, -1, dtype=np.int64)
        self.episode_starts = np.zeros(self.frame_capacity, dtype=np.bool_)
        self.transition_frame_ids = np.empty(capacity, dtype=np.int64)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.dones = np.empty(capacity, dtype=np.bool_)
        self.position = 0
        self.size = 0
        self.inserted = 0
        self.current_frame_id = 0
        self.rng = np.random.default_rng(seed)
        self.priority_alpha = priority_alpha
        self.sum_tree = SumTree(capacity) if prioritized else None
        self.priorities = (
            np.zeros(capacity, dtype=np.float64) if prioritized else None
        )
        self.max_priority = 1.0

    @staticmethod
    def _latest_frame(observation: np.ndarray) -> np.ndarray:
        if observation.shape != OBSERVATION_SHAPE:
            raise ValueError(
                f"Expected observation shape {OBSERVATION_SHAPE}, got {observation.shape}."
            )
        return np.asarray(observation[-1], dtype=np.uint8)

    def _write_frame(self, frame_id: int, frame: np.ndarray, episode_start: bool) -> None:
        slot = frame_id % self.frame_capacity
        self.frames[slot] = frame
        self.frame_ids[slot] = frame_id
        self.episode_starts[slot] = episode_start

    def start(self, observation: np.ndarray) -> None:
        """Store the initial observation before the first transition."""
        self._write_frame(0, self._latest_frame(observation), episode_start=True)

    def start_episode(self, observation: np.ndarray) -> None:
        """Replace a terminal frame with the reset frame at the same time index."""
        self._write_frame(
            self.current_frame_id,
            self._latest_frame(observation),
            episode_start=True,
        )

    def add(
        self,
        action: int,
        reward: float,
        done: bool,
        next_observation: np.ndarray,
    ) -> None:
        next_frame_id = self.current_frame_id + 1
        slot = self.position
        self.transition_frame_ids[slot] = self.current_frame_id
        self.actions[slot] = action
        self.rewards[slot] = reward
        self.dones[slot] = done
        self._write_frame(
            next_frame_id,
            self._latest_frame(next_observation),
            episode_start=False,
        )
        if self.sum_tree is not None and self.priorities is not None:
            self.priorities[slot] = self.max_priority
            self.sum_tree.update(slot, self.max_priority**self.priority_alpha)

        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.inserted += 1
        self.current_frame_id = next_frame_id

    def _get_frame(self, frame_id: int) -> np.ndarray:
        slot = frame_id % self.frame_capacity
        if self.frame_ids[slot] != frame_id:
            raise RuntimeError(f"Replay frame {frame_id} has been overwritten.")
        return self.frames[slot]

    def _stack(self, frame_id: int) -> np.ndarray:
        start_id = None
        for candidate in range(frame_id, frame_id - 4, -1):
            slot = candidate % self.frame_capacity
            if self.frame_ids[slot] != candidate:
                break
            if self.episode_starts[slot]:
                start_id = candidate
                break

        frame_ids = [frame_id - offset for offset in range(3, -1, -1)]
        if start_id is not None:
            frame_ids = [max(start_id, item) for item in frame_ids]
        return np.stack([self._get_frame(item) for item in frame_ids])

    def _validate_batch_size(self, batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")
        if self.size < batch_size:
            raise ValueError(
                f"Need at least {batch_size} transitions, only have {self.size}."
            )

    def _build_batch(
        self, slots: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        batch_size = len(slots)
        state_ids = self.transition_frame_ids[slots]
        states = np.empty((batch_size, *OBSERVATION_SHAPE), dtype=np.uint8)
        next_states = np.empty_like(states)
        for row, frame_id in enumerate(state_ids):
            states[row] = self._stack(int(frame_id))
            next_states[row] = self._stack(int(frame_id) + 1)
        return (
            states,
            self.actions[slots],
            self.rewards[slots],
            next_states,
            self.dones[slots],
        )

    def sample(
        self, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self._validate_batch_size(batch_size)
        slots = self.rng.integers(0, self.size, size=batch_size)
        return self._build_batch(slots)

    def sample_prioritized(
        self, batch_size: int, beta: float
    ) -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        np.ndarray,
        np.ndarray,
    ]:
        self._validate_batch_size(batch_size)
        if self.sum_tree is None or self.priorities is None:
            raise RuntimeError("Prioritized sampling is not enabled for this buffer.")
        if not np.isfinite(beta) or not 0 <= beta <= 1:
            raise ValueError("Importance-sampling beta must be between 0 and 1.")

        total_priority = self.sum_tree.total
        if total_priority <= 0:
            raise RuntimeError("Cannot sample a replay buffer with zero total priority.")

        segment_size = total_priority / batch_size
        masses = (
            np.arange(batch_size, dtype=np.float64) + self.rng.random(batch_size)
        ) * segment_size
        masses = np.minimum(masses, np.nextafter(total_priority, 0.0))
        samples = [self.sum_tree.get(float(mass)) for mass in masses]
        slots = np.asarray([sample[0] for sample in samples], dtype=np.int64)
        probabilities = np.asarray(
            [sample[1] / total_priority for sample in samples],
            dtype=np.float64,
        )

        weights = (self.size * probabilities) ** -beta
        weights = (weights / np.max(weights)).astype(np.float32)
        return self._build_batch(slots), slots, weights

    def update_priorities(
        self, indices: np.ndarray, td_errors: np.ndarray
    ) -> None:
        if self.sum_tree is None or self.priorities is None:
            raise RuntimeError("Prioritized sampling is not enabled for this buffer.")

        indices = np.asarray(indices, dtype=np.int64)
        td_errors = np.asarray(td_errors, dtype=np.float64)
        if indices.ndim != 1 or td_errors.shape != indices.shape or indices.size == 0:
            raise ValueError("Indices and TD errors must be non-empty 1D arrays of equal size.")
        if np.any(indices < 0) or np.any(indices >= self.size):
            raise IndexError("Priority update index is outside the active replay buffer.")
        if not np.all(np.isfinite(td_errors)):
            raise ValueError("TD errors must be finite.")

        new_priorities = np.abs(td_errors) + 1e-6
        for index in np.unique(indices):
            priority = float(np.max(new_priorities[indices == index]))
            self.priorities[index] = priority
            self.sum_tree.update(index, priority**self.priority_alpha)
        self.max_priority = max(self.max_priority, float(np.max(new_priorities)))


def make_env(
    seed: int,
    render_mode: str | None = None,
    raw_frame_callback: Callable[[np.ndarray], None] | None = None,
) -> gym.Env:
    gym.register_envs(ale_py)
    env = gym.make(
        "ALE/SpaceInvaders-v5",
        frameskip=1,
        repeat_action_probability=0.25,
        render_mode=render_mode,
    )
    if raw_frame_callback is not None:
        if render_mode != "rgb_array":
            raise ValueError("Raw frame capture requires render_mode='rgb_array'.")
        env = RawFrameCapture(env, raw_frame_callback)
    env = AtariPreprocessing(
        env,
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        grayscale_obs=True,
        scale_obs=False,
    )
    env = FrameStackObservation(env, stack_size=4)
    env.action_space.seed(seed)
    return env


def epsilon_at(step: int, anneal_steps: int) -> float:
    fraction = min(step / max(anneal_steps, 1), 1.0)
    return 1.0 + fraction * (0.01 - 1.0)


def priority_beta_at(step: int, beta_start: float, anneal_steps: int) -> float:
    if step < 0 or anneal_steps <= 0:
        raise ValueError("Step must be non-negative and beta anneal steps positive.")
    if not np.isfinite(beta_start) or not 0 <= beta_start <= 1:
        raise ValueError("Priority beta start must be between 0 and 1.")
    fraction = min(step / anneal_steps, 1.0)
    return beta_start + fraction * (1.0 - beta_start)


def choose_action(
    network: QNetwork,
    observation: np.ndarray,
    action_count: int,
    epsilon: float,
    device: torch.device,
) -> int:
    if random.random() < epsilon:
        return random.randrange(action_count)
    state = torch.as_tensor(observation, device=device).unsqueeze(0).float().div_(255.0)
    with torch.no_grad():
        return int(network(state).argmax(dim=1).item())


def _bootstrap_q_values(
    online: nn.Module,
    target: nn.Module,
    next_states: torch.Tensor,
    double_dqn: bool,
) -> torch.Tensor:
    with torch.no_grad():
        target_values = target(next_states)
        if double_dqn:
            next_actions = online(next_states).argmax(dim=1, keepdim=True)
            return target_values.gather(1, next_actions).squeeze(1)
        return target_values.max(dim=1).values


def optimize(
    online: QNetwork,
    target: QNetwork,
    optimizer: torch.optim.Optimizer,
    replay: FrameReplayBuffer,
    batch_size: int,
    gamma: float,
    device: torch.device,
    double_dqn: bool = False,
    replay_sampling: str = "uniform",
    priority_beta: float = 0.4,
) -> float:
    sample_indices = None
    importance_weights = None
    if replay_sampling == "prioritized":
        batch, sample_indices, importance_weights = replay.sample_prioritized(
            batch_size,
            beta=priority_beta,
        )
    elif replay_sampling == "uniform":
        batch = replay.sample(batch_size)
    else:
        raise ValueError(f"Unknown replay sampling mode: {replay_sampling!r}.")
    states, actions, rewards, next_states, dones = batch
    state_tensor = torch.as_tensor(states, device=device).float().div_(255.0)
    next_state_tensor = torch.as_tensor(next_states, device=device).float().div_(255.0)
    action_tensor = torch.as_tensor(actions, device=device).unsqueeze(1)
    reward_tensor = torch.as_tensor(rewards, device=device)
    done_tensor = torch.as_tensor(dones, device=device, dtype=torch.float32)

    current_q = online(state_tensor).gather(1, action_tensor).squeeze(1)
    next_q = _bootstrap_q_values(online, target, next_state_tensor, double_dqn)
    expected_q = reward_tensor + gamma * (1.0 - done_tensor) * next_q

    if importance_weights is None:
        loss = nn.functional.smooth_l1_loss(current_q, expected_q)
    else:
        td_errors = expected_q - current_q
        per_sample_loss = nn.functional.smooth_l1_loss(
            current_q,
            expected_q,
            reduction="none",
        )
        weight_tensor = torch.as_tensor(importance_weights, device=device)
        loss = (per_sample_loss * weight_tensor).mean()

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(online.parameters(), max_norm=10.0)
    optimizer.step()
    if sample_indices is not None:
        replay.update_priorities(
            sample_indices,
            td_errors.detach().abs().cpu().numpy(),
        )
    return float(loss.item())


def evaluate(
    network: QNetwork,
    device: torch.device,
    seed: int,
    episodes: int,
) -> list[EvaluationResult]:
    env = make_env(seed, render_mode="rgb_array")
    results: list[EvaluationResult] = []
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            wave_tracker = WaveTracker()
            wave_tracker.reset(env.render(), env.unwrapped.ale.lives())
            total_reward = 0.0
            length = 0
            done = False
            while not done:
                action = choose_action(
                    network,
                    np.asarray(observation),
                    env.action_space.n,
                    epsilon=0.0,
                    device=device,
                )
                observation, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
                length += 1
                done = terminated or truncated
                wave_tracker.update(
                    env.render(),
                    env.unwrapped.ale.lives(),
                    done=done,
                )
            results.append(EvaluationResult(total_reward, length, wave_tracker.wave))
    finally:
        env.close()
    return results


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


def _save_periodic_checkpoints(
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


def _validate_best_checkpoint(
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


def _update_best_checkpoint(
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
    best_return = _validate_best_checkpoint(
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("dqn", "double-dqn"), default="dqn")
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--replay-capacity", type=int, default=100_000)
    parser.add_argument(
        "--replay-sampling",
        choices=("uniform", "prioritized"),
        default="uniform",
    )
    parser.add_argument("--priority-alpha", type=float, default=0.6)
    parser.add_argument("--priority-beta-start", type=float, default=0.4)
    parser.add_argument("--priority-beta-anneal-steps", type=int, default=5_000_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-starts", type=int, default=50_000)
    parser.add_argument("--train-frequency", type=int, default=4)
    parser.add_argument("--target-update-frequency", type=int, default=10_000)
    parser.add_argument("--epsilon-anneal-steps", type=int, default=1_000_000)
    parser.add_argument("--eval-interval", type=int, default=100_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--checkpoint-interval", type=int, default=100_000)
    parser.add_argument("--log-interval", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/spaceinvaders_dqn"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Evaluate --resume without collecting training experience.",
    )
    args = parser.parse_args()
    if args.total_steps <= 0 or args.batch_size <= 0:
        parser.error("--total-steps and --batch-size must be positive.")
    if not np.isfinite(args.priority_alpha) or args.priority_alpha < 0:
        parser.error("--priority-alpha must be finite and non-negative.")
    if (
        not np.isfinite(args.priority_beta_start)
        or not 0 <= args.priority_beta_start <= 1
    ):
        parser.error("--priority-beta-start must be between 0 and 1.")
    if args.priority_beta_anneal_steps <= 0:
        parser.error("--priority-beta-anneal-steps must be positive.")
    if args.learning_starts < args.batch_size:
        parser.error("--learning-starts must be at least --batch-size.")
    if args.learning_starts > args.replay_capacity:
        parser.error("--learning-starts cannot exceed --replay-capacity.")
    if args.train_frequency <= 0 or args.target_update_frequency <= 0:
        parser.error("Training and target update frequencies must be positive.")
    if args.eval_interval < 0 or args.checkpoint_interval <= 0 or args.log_interval <= 0:
        parser.error("Evaluation interval cannot be negative; other intervals must be positive.")
    if args.eval_episodes <= 0:
        parser.error("--eval-episodes must be positive.")
    if args.eval_only and args.resume is None:
        parser.error("--eval-only requires --resume.")
    return args


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )

    env = make_env(args.seed)
    action_count = env.action_space.n
    online = QNetwork(action_count).to(device)
    target = QNetwork(action_count).to(device)
    target.load_state_dict(online.state_dict())
    target.eval()
    optimizer = torch.optim.Adam(online.parameters(), lr=1e-4)
    global_step = 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.csv"
    best_checkpoint_path = args.output_dir / "best.pt"
    eval_seed = args.seed + 10_000
    best_eval_return = _validate_best_checkpoint(
        best_checkpoint_path,
        args.algorithm,
        args.eval_episodes,
        eval_seed,
    )
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint["action_count"] != action_count:
            raise ValueError("Checkpoint action count does not match the environment.")
        checkpoint_algorithm = checkpoint.get("algorithm", "dqn")
        if checkpoint_algorithm != args.algorithm:
            raise ValueError(
                f"Checkpoint uses {checkpoint_algorithm!r}, but "
                f"--algorithm is {args.algorithm!r}."
            )
        online.load_state_dict(checkpoint["online_state_dict"])
        target.load_state_dict(checkpoint["target_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        global_step = int(checkpoint["step"])
        if args.eval_only:
            env.close()
            results = evaluate(
                online,
                device,
                seed=eval_seed,
                episodes=args.eval_episodes,
            )
            for episode, result in enumerate(results, start=1):
                print(
                    f"evaluation episode={episode} return={result.score:.1f} "
                    f"length={result.length} max_wave={result.max_wave}"
                )
            print(
                f"checkpoint_step={global_step} "
                f"mean_return={np.mean([result.score for result in results]):.1f} "
                f"mean_max_wave={np.mean([result.max_wave for result in results]):.1f} "
                f"best_wave={max(result.max_wave for result in results)}"
            )
            _append_evaluation_results(metrics_path, global_step, results)
            improved, best_eval_return = _update_best_checkpoint(
                best_checkpoint_path,
                online,
                target,
                optimizer,
                global_step,
                action_count,
                args.algorithm,
                results,
                eval_seed,
            )
            if improved:
                print(f"New best checkpoint: {best_checkpoint_path}")
            else:
                print(f"Best evaluation mean return remains {best_eval_return:.1f}.")
            print(f"Evaluation rows appended to: {metrics_path}")
            return
        print("Loaded model and optimizer; replay buffer starts empty.")

    print(
        f"Training algorithm: {args.algorithm}; "
        f"replay_sampling={args.replay_sampling}"
    )
    if args.replay_sampling == "prioritized":
        print(
            f"Prioritized replay: alpha={args.priority_alpha:.2f}, "
            f"beta={args.priority_beta_start:.2f}->1.00 over "
            f"{args.priority_beta_anneal_steps} steps"
        )
    if args.resume is not None:
        baseline_results = evaluate(
            online,
            device,
            seed=eval_seed,
            episodes=args.eval_episodes,
        )
        _append_evaluation_results(metrics_path, global_step, baseline_results)
        improved, best_eval_return = _update_best_checkpoint(
            best_checkpoint_path,
            online,
            target,
            optimizer,
            global_step,
            action_count,
            args.algorithm,
            baseline_results,
            eval_seed,
        )
        baseline_mean = float(np.mean([result.score for result in baseline_results]))
        print(
            f"Resume baseline step={global_step} "
            f"mean_return={baseline_mean:.1f} "
            f"best_checkpoint={'updated' if improved else 'unchanged'}"
        )
    replay = FrameReplayBuffer(
        args.replay_capacity,
        args.seed,
        prioritized=args.replay_sampling == "prioritized",
        priority_alpha=args.priority_alpha,
    )
    observation, _ = env.reset(seed=args.seed)
    replay.start(np.asarray(observation))
    episode_return = 0.0
    episode_length = 0
    episode_count = 0
    losses: list[float] = []
    session_start_step = global_step
    start_time = time.time()
    _ensure_metrics_schema(metrics_path)
    write_header = not metrics_path.exists() or metrics_path.stat().st_size == 0

    try:
        with metrics_path.open("a", newline="", encoding="utf-8") as metrics_file:
            writer = csv.DictWriter(metrics_file, fieldnames=METRIC_FIELDS)
            if write_header:
                writer.writeheader()

            while global_step < args.total_steps:
                epsilon = epsilon_at(global_step, args.epsilon_anneal_steps)
                action = choose_action(
                    online,
                    np.asarray(observation),
                    action_count,
                    epsilon,
                    device,
                )
                next_observation, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                replay.add(
                    action,
                    float(np.sign(reward)),
                    done,
                    np.asarray(next_observation),
                )
                episode_return += float(reward)
                episode_length += 1
                global_step += 1

                if (
                    replay.size >= args.learning_starts
                    and global_step % args.train_frequency == 0
                ):
                    priority_beta = 0.4
                    if args.replay_sampling == "prioritized":
                        priority_beta = priority_beta_at(
                            global_step,
                            args.priority_beta_start,
                            args.priority_beta_anneal_steps,
                        )
                    losses.append(
                        optimize(
                            online,
                            target,
                            optimizer,
                            replay,
                            args.batch_size,
                            gamma=0.99,
                            device=device,
                            double_dqn=args.algorithm == "double-dqn",
                            replay_sampling=args.replay_sampling,
                            priority_beta=priority_beta,
                        )
                    )

                if global_step % args.target_update_frequency == 0:
                    target.load_state_dict(online.state_dict())

                if done:
                    episode_count += 1
                    fps = (global_step - session_start_step) / max(
                        time.time() - start_time,
                        1e-6,
                    )
                    writer.writerow(
                        {
                            "step": global_step,
                            "kind": "train",
                            "episode": episode_count,
                            "return": episode_return,
                            "length": episode_length,
                            "max_wave": "",
                            "epsilon": epsilon,
                            "fps": round(fps, 2),
                        }
                    )
                    metrics_file.flush()
                    observation, _ = env.reset()
                    replay.start_episode(np.asarray(observation))
                    episode_return = 0.0
                    episode_length = 0
                else:
                    observation = next_observation

                if global_step % args.log_interval == 0:
                    mean_loss = float(np.mean(losses[-1_000:])) if losses else float("nan")
                    fps = (global_step - session_start_step) / max(
                        time.time() - start_time,
                        1e-6,
                    )
                    print(
                        f"progress={global_step}/{args.total_steps} "
                        f"epsilon={epsilon:.3f} loss={mean_loss:.4f} fps={fps:.1f}"
                    )

                if args.eval_interval and global_step % args.eval_interval == 0:
                    results = evaluate(
                        online,
                        device,
                        seed=eval_seed,
                        episodes=args.eval_episodes,
                    )
                    for eval_episode, result in enumerate(results, start=1):
                        writer.writerow(
                            {
                                "step": global_step,
                                "kind": "eval",
                                "episode": eval_episode,
                                "return": result.score,
                                "length": result.length,
                                "max_wave": result.max_wave,
                                "epsilon": 0.0,
                                "fps": "",
                            }
                        )
                    metrics_file.flush()
                    mean_score = float(np.mean([result.score for result in results]))
                    mean_wave = float(np.mean([result.max_wave for result in results]))
                    improved, best_eval_return = _update_best_checkpoint(
                        best_checkpoint_path,
                        online,
                        target,
                        optimizer,
                        global_step,
                        action_count,
                        args.algorithm,
                        results,
                        eval_seed,
                    )
                    print(
                        f"evaluation step={global_step} "
                        f"mean_return={mean_score:.1f} "
                        f"mean_max_wave={mean_wave:.1f} "
                        f"best_wave={max(result.max_wave for result in results)} "
                        f"episodes={len(results)} "
                        f"best_checkpoint={'updated' if improved else 'unchanged'}"
                    )

                if (
                    global_step % args.checkpoint_interval == 0
                    or global_step % ARCHIVE_CHECKPOINT_INTERVAL == 0
                ):
                    _save_periodic_checkpoints(
                        args.output_dir,
                        online,
                        target,
                        optimizer,
                        global_step,
                        action_count,
                        args.algorithm,
                        args.checkpoint_interval,
                    )

        save_checkpoint(
            args.output_dir / "latest.pt",
            online,
            target,
            optimizer,
            global_step,
            action_count,
            args.algorithm,
        )
    finally:
        env.close()

    print(f"Training finished at step {global_step}.")
    print(f"Checkpoint: {args.output_dir / 'latest.pt'}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
