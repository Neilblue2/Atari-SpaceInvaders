"""Train a convolutional DQN agent on Atari Space Invaders."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import platform
import importlib.metadata
from collections import deque
from dataclasses import asdict
import random
import time
from pathlib import Path

import numpy as np
from gymnasium.vector import AsyncVectorEnv, AutoresetMode


DISCOUNT = 0.99


def _load_runtime() -> None:
    global torch, ARCHIVE_CHECKPOINT_INTERVAL, save_checkpoint
    global save_periodic_checkpoints, update_best_checkpoint, validate_best_checkpoint
    global make_env, make_env_thunk, HeldOutStates, evaluate, choose_actions
    global epsilon_at, optimize, priority_beta_at, METRIC_FIELDS
    global append_evaluation_results, ensure_metrics_schema, QNetwork, FrameReplayBuffer

    import torch
    from scripts.checkpoints import (
        ARCHIVE_CHECKPOINT_INTERVAL,
        save_checkpoint,
        save_periodic_checkpoints,
        update_best_checkpoint,
        validate_best_checkpoint,
    )
    from scripts.environment import make_env, make_env_thunk
    from scripts.diagnostics import HeldOutStates
    from scripts.evaluation import evaluate
    from scripts.learning import choose_actions, epsilon_at, optimize, priority_beta_at
    from scripts.metrics import append_evaluation_results, METRIC_FIELDS, ensure_metrics_schema
    from scripts.model import QNetwork
    from scripts.replay import FrameReplayBuffer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("dqn", "double-dqn", "dueling-dqn", "d3qn"), default="dqn")
    parser.add_argument("--no-max-pool", action="store_true")
    parser.add_argument(
        "--no-episodic-life",
        action="store_true",
        help=(
            "Train on full episodes instead of ending the episode on life loss "
            "(EpisodicLife). Evaluation always uses full episodes regardless."
        ),
    )
    parser.add_argument(
        "--n-step",
        type=int,
        default=1,
        help="N-step return length for replay targets (1 = one-step TD).",
    )
    parser.add_argument(
        "--reward-mode",
        choices=("sign", "magnitude"),
        default="sign",
        help=(
            "Training reward transform: 'sign' clips to {-1,0,+1} (standard DQN), "
            "'magnitude' divides the raw ALE reward by --reward-scale."
        ),
    )
    parser.add_argument(
        "--reward-scale",
        type=float,
        default=10.0,
        help="Divisor used by --reward-mode magnitude.",
    )
    parser.add_argument(
        "--reward-clip",
        type=float,
        default=None,
        help=(
            "Clip the raw ALE reward to this value before applying the reward "
            "transform (None = no clip)."
        ),
    )
    parser.add_argument(
        "--shaping",
        choices=("none", "invaders", "wave"),
        default="none",
        help=(
            "Potential-based reward shaping: 'invaders' uses the number of "
            "invaders left in the current wave, 'wave' rewards clearing a wave."
        ),
    )
    parser.add_argument(
        "--shaping-weight",
        type=float,
        default=0.5,
        help="Potential weight for --shaping invaders or wave.",
    )
    parser.add_argument(
        "--survival-bonus",
        type=float,
        default=0.0,
        help=(
            "Constant reward added on every non-terminal step, giving the "
            "policy a dense signal to stay alive (0 = disabled)."
        ),
    )
    parser.add_argument(
        "--death-penalty",
        type=float,
        default=0.0,
        help=(
            "Penalty subtracted from the training reward on each life loss "
            "(0 = disabled)."
        ),
    )
    parser.add_argument(
        "--dodge-bonus",
        type=float,
        default=0.0,
        help=(
            "Bonus added to the training reward on each successful dodge of a "
            "threatening bullet (0 = disabled)."
        ),
    )
    parser.add_argument(
        "--optimizer",
        choices=("adam", "rmsprop"),
        default="adam",
        help="Optimizer; rmsprop uses the Nature DQN settings by default.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override the optimizer default learning rate.",
    )
    parser.add_argument("--adam-eps", type=float, default=1.5e-4)
    parser.add_argument("--rmsprop-alpha", type=float, default=0.95)
    parser.add_argument("--rmsprop-eps", type=float, default=0.01)
    parser.add_argument("--rmsprop-momentum", type=float, default=0.95)
    parser.add_argument("--no-is", action="store_true")
    parser.add_argument("--held-out-count", type=int, default=0)
    parser.add_argument("--held-out-horizon", type=int, default=1000)
    parser.add_argument(
        "--q-bias-interval",
        type=int,
        default=1_000_000,
        help=(
            "Measure held-out Q-bias every N agent steps at evaluation points; "
            "0 disables the diagnostic. The measurement is pure diagnostics and "
            "does not affect training."
        ),
    )
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--replay-capacity", type=int, default=100_000)
    parser.add_argument(
        "--replay-sampling",
        choices=("uniform", "prioritized"),
        default="uniform",
    )
    parser.add_argument("--priority-epsilon", type=float, default=1e-6)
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
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=30_000,
        help=(
            "Validation seed used for training-time evaluation and best "
            "checkpoint selection. Keep this disjoint from the final test "
            "seed set."
        ),
    )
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
    if args.held_out_count < 0 or args.held_out_horizon <= 0:
        parser.error("Invalid held-out count or horizon.")
    if args.q_bias_interval < 0:
        parser.error("--q-bias-interval must be non-negative (0 disables it).")
    if args.n_step < 1:
        parser.error("--n-step must be at least 1.")
    if args.reward_scale <= 0:
        parser.error("--reward-scale must be positive.")
    if args.reward_clip is not None and args.reward_clip <= 0:
        parser.error("--reward-clip must be positive when set.")
    if args.survival_bonus < 0:
        parser.error("--survival-bonus must be non-negative.")
    if args.death_penalty < 0:
        parser.error("--death-penalty must be non-negative.")
    if args.dodge_bonus < 0:
        parser.error("--dodge-bonus must be non-negative.")
    if args.shaping_weight < 0:
        parser.error("--shaping-weight must be non-negative.")
    if args.learning_rate is not None and args.learning_rate <= 0:
        parser.error("--learning-rate must be positive.")
    if args.adam_eps <= 0 or args.rmsprop_eps <= 0:
        parser.error("Optimizer epsilon values must be positive.")
    if not 0 <= args.rmsprop_alpha < 1 or not 0 <= args.rmsprop_momentum < 1:
        parser.error("--rmsprop-alpha and --rmsprop-momentum must be in [0, 1).")
    if args.total_steps <= 0 or args.batch_size <= 0 or args.num_envs <= 0:
        parser.error("--total-steps and --batch-size must be positive.")
    if args.total_steps % args.num_envs:
        parser.error("--total-steps must be divisible by --num-envs.")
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
    if (
        args.eval_interval < 0
        or args.checkpoint_interval <= 0
        or args.log_interval <= 0
    ):
        parser.error(
            "Evaluation interval cannot be negative; "
            "other intervals must be positive."
        )
    if args.eval_episodes <= 0:
        parser.error("--eval-episodes must be positive.")
    if args.eval_only and args.resume is None:
        parser.error("--eval-only requires --resume.")
    return args


def _select_device(requested_device: str) -> torch.device:
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if requested_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested_device)


def _load_checkpoint(
    path: Path,
    online: QNetwork,
    target: QNetwork,
    optimizer: torch.optim.Optimizer,
    action_count: int,
    algorithm: str,
    device: torch.device,
) -> int:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint["action_count"] != action_count:
        raise ValueError("Checkpoint action count does not match the environment.")
    checkpoint_algorithm = checkpoint.get("algorithm", "dqn")
    if checkpoint_algorithm != algorithm:
        raise ValueError(
            f"Checkpoint uses {checkpoint_algorithm!r}, but "
            f"--algorithm is {algorithm!r}."
        )
    online.load_state_dict(checkpoint["online_state_dict"])
    target.load_state_dict(checkpoint["target_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return int(checkpoint["step"])


def _evaluate_checkpoint(
    online: QNetwork,
    target: QNetwork,
    optimizer: torch.optim.Optimizer,
    step: int,
    action_count: int,
    algorithm: str,
    eval_seed: int,
    eval_episodes: int,
    metrics_path: Path,
    best_checkpoint_path: Path,
    device: torch.device,
    max_pool: bool = True,
) -> None:
    results = evaluate(
        online,
        device,
        seed=eval_seed,
        episodes=eval_episodes,
        max_pool=max_pool,
    )
    for episode, result in enumerate(results, start=1):
        print(
            f"evaluation episode={episode} return={result.score:.1f} "
            f"length={result.length} max_wave={result.max_wave}"
        )
    print(
        f"checkpoint_step={step} "
        f"mean_return={np.mean([result.score for result in results]):.1f} "
        f"mean_max_wave={np.mean([result.max_wave for result in results]):.1f} "
        f"best_wave={max(result.max_wave for result in results)}"
    )
    append_evaluation_results(metrics_path, step, results)
    improved, best_return = update_best_checkpoint(
        best_checkpoint_path,
        online,
        target,
        optimizer,
        step,
        action_count,
        algorithm,
        results,
        eval_seed,
    )
    if improved:
        print(f"New best checkpoint: {best_checkpoint_path}")
    else:
        print(f"Best evaluation mean return remains {best_return:.1f}.")
    print(f"Evaluation rows appended to: {metrics_path}")


def _evaluate_resume_baseline(
    online: QNetwork,
    target: QNetwork,
    optimizer: torch.optim.Optimizer,
    step: int,
    action_count: int,
    algorithm: str,
    eval_seed: int,
    eval_episodes: int,
    metrics_path: Path,
    best_checkpoint_path: Path,
    device: torch.device,
    max_pool: bool = True,
) -> None:
    results = evaluate(online, device, seed=eval_seed, episodes=eval_episodes, max_pool=max_pool)
    append_evaluation_results(metrics_path, step, results)
    improved, _ = update_best_checkpoint(
        best_checkpoint_path,
        online,
        target,
        optimizer,
        step,
        action_count,
        algorithm,
        results,
        eval_seed,
    )
    mean_return = float(np.mean([result.score for result in results]))
    print(
        f"Resume baseline step={step} "
        f"mean_return={mean_return:.1f} "
        f"best_checkpoint={'updated' if improved else 'unchanged'}"
    )


def _info_values(infos: dict, key: str, count: int) -> np.ndarray:
    """Read a per-env info field, preferring the final step on autoreset.

    Gymnasium's SAME_STEP vector autoreset returns reset info at the top level
    on a terminal step and stores the final step's info under ``final_info``.
    """
    values = np.zeros(count, dtype=np.float64)
    if key in infos:
        values[:] = np.asarray(infos[key], dtype=np.float64)
    final_info = infos.get("final_info")
    final_mask = infos.get("_final_info")
    if (
        final_info is not None
        and final_mask is not None
        and key in final_info
    ):
        mask = np.asarray(final_mask, dtype=bool)
        final_values = np.asarray(final_info[key], dtype=np.float64)
        values[mask] = final_values[mask]
    return values


def _replay_observations(next_observations, terminated, truncated, infos):
    """Recover the final frame for timeouts under SAME_STEP autoreset."""
    timeouts = np.flatnonzero(truncated & ~terminated)
    if not len(timeouts):
        return next_observations
    frames = next_observations.copy()
    for index in timeouts:
        frames[index] = infos["final_obs"][index]
    return frames


def _add_nstep_transitions(
    replay: FrameReplayBuffer,
    queues: list[deque],
    actions: np.ndarray,
    rewards: np.ndarray,
    dones: np.ndarray,
    next_observations: np.ndarray,
    gamma: float,
    terminated: np.ndarray | None = None,
) -> None:
    """Append one frame per env and emit n-step transitions.

    ``rewards`` must already be the per-step training reward (base transform +
    shaping); this function only discounts and accumulates it. A sliding window
    of ``n_step`` steps gives one transition per step. When an episode ends, the
    remaining partial windows are flushed. Only terminations mask bootstrap.
    """
    for env_id, queue in enumerate(queues):
        state_frame_id = int(replay.current_frame_ids[env_id])
        next_frame_id = replay.append_observation(
            np.asarray(next_observations[env_id]), env_id
        )
        queue.append(
            (
                state_frame_id,
                int(actions[env_id]),
                float(rewards[env_id]),
                bool(dones[env_id]),
                next_frame_id,
            )
        )
        if dones[env_id]:
            entries = list(queue)
            for start in range(len(entries)):
                discounted = 0.0
                discount = 1.0
                for entry in entries[start:]:
                    discounted += discount * entry[2]
                    discount *= gamma
                replay.add_transition(
                    entries[start][0],
                    entries[-1][4],
                    entries[start][1],
                    discounted,
                    bool(dones[env_id] if terminated is None else terminated[env_id]),
                    env_id,
                    horizon=len(entries) - start,
                )
            queue.clear()
        elif len(queue) == replay.n_step:
            discounted = 0.0
            discount = 1.0
            for entry in queue:
                discounted += discount * entry[2]
                discount *= gamma
            oldest = queue.popleft()
            replay.add_transition(
                oldest[0],
                next_frame_id,
                oldest[1],
                discounted,
                False,
                env_id,
            )


def _run_training(
    args: argparse.Namespace,
    env: AsyncVectorEnv,
    online: QNetwork,
    target: QNetwork,
    optimizer: torch.optim.Optimizer,
    replay: FrameReplayBuffer,
    device: torch.device,
    action_count: int,
    global_step: int,
    eval_seed: int,
    best_eval_return: float,
    metrics_path: Path,
    best_checkpoint_path: Path,
    held_out: HeldOutStates | None,
) -> int:
    observations, _ = env.reset(seed=[args.seed + index for index in range(args.num_envs)])
    for env_id, observation in enumerate(observations):
        replay.start(np.asarray(observation), env_id)
    gamma = DISCOUNT
    nstep_queues = [deque() for _ in range(args.num_envs)]
    episode_returns = np.zeros(args.num_envs, dtype=np.float64)
    episode_lengths = np.zeros(args.num_envs, dtype=np.int64)
    episode_count = 0
    losses: list[float] = []
    td_errors: list[float] = []
    updates = 0
    action_rng = np.random.default_rng(args.seed + 1)
    session_start_step = global_step
    start_time = time.time()
    next_eval_step = (
        ((global_step // args.eval_interval) + 1) * args.eval_interval
        if args.eval_interval
        else None
    )
    next_checkpoint_step = (
        ((global_step // args.checkpoint_interval) + 1)
        * args.checkpoint_interval
    )
    ensure_metrics_schema(metrics_path)
    write_header = not metrics_path.exists() or metrics_path.stat().st_size == 0

    with metrics_path.open("a", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=METRIC_FIELDS)
        if write_header:
            writer.writeheader()

        while global_step < args.total_steps:
            epsilon = epsilon_at(global_step, args.epsilon_anneal_steps)
            actions = choose_actions(
                online,
                np.asarray(observations),
                action_count,
                epsilon,
                device,
                action_rng,
            )
            next_observations, rewards, terminated, truncated, infos = env.step(actions)
            dones = np.logical_or(terminated, truncated)
            # ``rewards`` already contains the configured base transform and
            # potential shaping; keep the raw ALE reward for comparable logs.
            replay_obs = _replay_observations(next_observations, terminated, truncated, infos)
            if args.n_step == 1:
                replay.add_batch(
                    actions,
                    rewards,
                    terminated,
                    replay_obs,
                )
            else:
                _add_nstep_transitions(
                    replay,
                    nstep_queues,
                    actions,
                    rewards,
                    dones,
                    replay_obs,
                    gamma,
                    terminated=terminated,
                )
            episode_returns += _info_values(
                infos, "raw_reward", args.num_envs
            )
            episode_lengths += 1
            global_step += args.num_envs

            if (
                replay.size >= args.learning_starts
                and global_step % args.train_frequency == 0
            ):
                for update_index in range(args.num_envs):
                    update_step = global_step - args.num_envs + update_index + 1
                    priority_beta = 0.4
                    if args.replay_sampling == "prioritized":
                        priority_beta = priority_beta_at(
                            update_step,
                            args.priority_beta_start,
                            args.priority_beta_anneal_steps,
                        )
                    if args.no_is:
                        priority_beta = 0.0
                    updates += 1
                    losses.append(
                        optimize(
                            online,
                            target,
                            optimizer,
                            replay,
                            args.batch_size,
                            gamma=gamma,
                            device=device,
                            double_dqn=args.algorithm in ("double-dqn", "d3qn"),
                            replay_sampling=args.replay_sampling,
                            priority_beta=priority_beta,
                            td_errors_out=td_errors,
                            n_step=args.n_step,
                        )
                    )
                    if updates % args.target_update_frequency == 0:
                        target.load_state_dict(online.state_dict())
                if len(losses) > 1000:
                    del losses[:-1000]

            for env_id in np.flatnonzero(dones):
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
                        "return": episode_returns[env_id],
                        "length": episode_lengths[env_id],
                        "max_wave": "",
                        "epsilon": epsilon,
                        "fps": round(fps, 2),
                    }
                )
                metrics_file.flush()
                replay.start_episode(
                    np.asarray(next_observations[env_id]), int(env_id),
                    timeout=bool(truncated[env_id] and not terminated[env_id]),
                )
                episode_returns[env_id] = 0.0
                episode_lengths[env_id] = 0
            observations = next_observations

            if global_step % args.log_interval == 0:
                mean_loss = (
                    float(np.mean(losses[-1_000:]))
                    if losses
                    else float("nan")
                )
                fps = (global_step - session_start_step) / max(
                    time.time() - start_time,
                    1e-6,
                )
                print(
                    f"progress={global_step}/{args.total_steps} "
                    f"epsilon={epsilon:.3f} loss={mean_loss:.4f} fps={fps:.1f}"
                )

            if next_eval_step is not None and global_step >= next_eval_step:
                results = evaluate(
                    online,
                    device,
                    seed=eval_seed,
                    episodes=args.eval_episodes,
                    max_pool=not args.no_max_pool,
                )
                measure_q_bias = (
                    held_out is not None
                    and args.q_bias_interval > 0
                    and global_step % args.q_bias_interval == 0
                )
                q_bias = (
                    held_out.measure(online, device, 202601, args.held_out_horizon)
                    if measure_q_bias
                    else None
                )
                with (args.output_dir / "eval_metrics.jsonl").open("a", encoding="utf-8") as log:
                    record = {"env_frames": global_step * 4, "agent_steps": global_step,
                              "elapsed_seconds": time.time() - start_time,
                              "fps_env_frames": 4 * (global_step - session_start_step) / max(time.time() - start_time, 1e-6),
                              "num_envs": args.num_envs,
                              "mean_abs_td_error": float(np.mean(td_errors[-1000:])) if td_errors else None,
                              "q_bias": q_bias,
                              "episodes": [asdict(result) for result in results]}
                    log.write(json.dumps(record) + "\n")
                for eval_episode, result in enumerate(results, start=1):
                    writer.writerow(
                        {
                            "step": global_step,
                            "kind": "eval",
                            "episode": eval_episode,
                            "return": result.score,
                            "length": result.length,
                            "max_wave": result.max_wave,
                            "epsilon": 0.05,
                            "fps": "",
                        }
                    )
                metrics_file.flush()
                mean_score = float(np.mean([result.score for result in results]))
                mean_wave = float(np.mean([result.max_wave for result in results]))
                improved, best_eval_return = update_best_checkpoint(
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
                next_eval_step += args.eval_interval

            if global_step >= next_checkpoint_step:
                save_periodic_checkpoints(
                    args.output_dir,
                    online,
                    target,
                    optimizer,
                    global_step,
                    action_count,
                    args.algorithm,
                    args.checkpoint_interval,
                )
                next_checkpoint_step += args.checkpoint_interval

    save_checkpoint(
        args.output_dir / "latest.pt",
        online,
        target,
        optimizer,
        global_step,
        action_count,
        args.algorithm,
    )
    return global_step


def main() -> None:
    _load_runtime()
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
    device = _select_device(args.device)

    held_out = HeldOutStates(args.held_out_count, 202600, not args.no_max_pool) if args.held_out_count else None
    env = AsyncVectorEnv(
        [
            make_env_thunk(
                args.seed + index,
                max_pool=not args.no_max_pool,
                training=not args.no_episodic_life,
                reward_mode=args.reward_mode,
                reward_scale=args.reward_scale,
                reward_clip=args.reward_clip,
                shaping=args.shaping,
                shaping_weight=args.shaping_weight,
                survival_bonus=args.survival_bonus,
                death_penalty=args.death_penalty,
                dodge_bonus=args.dodge_bonus,
                gamma=DISCOUNT,
            )
            for index in range(args.num_envs)
        ],
        autoreset_mode=AutoresetMode.SAME_STEP,
    )
    try:
        action_count = env.single_action_space.n
        online = QNetwork(action_count, dueling=args.algorithm in ("dueling-dqn", "d3qn")).to(device)
        target = QNetwork(action_count, dueling=args.algorithm in ("dueling-dqn", "d3qn")).to(device)
        target.load_state_dict(online.state_dict())
        target.eval()
        if args.optimizer == "rmsprop":
            learning_rate = (
                args.learning_rate if args.learning_rate is not None else 2.5e-4
            )
            optimizer = torch.optim.RMSprop(
                online.parameters(),
                lr=learning_rate,
                alpha=args.rmsprop_alpha,
                eps=args.rmsprop_eps,
                momentum=args.rmsprop_momentum,
            )
        else:
            learning_rate = (
                args.learning_rate if args.learning_rate is not None else 1e-4
            )
            optimizer = torch.optim.Adam(
                online.parameters(),
                lr=learning_rate,
                eps=args.adam_eps,
            )
        global_step = 0
        args.output_dir.mkdir(parents=True, exist_ok=True)
        metadata = vars(args).copy()
        metadata = {key: str(value) if isinstance(value, Path) else value for key, value in metadata.items()}
        metadata["action_meanings"] = list(env.call("get_action_meanings")[0])
        git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        metadata["python"] = platform.python_version()
        metadata["platform"] = platform.platform()
        metadata["processor"] = platform.processor()
        metadata["torch"] = torch.__version__
        metadata["gymnasium"] = importlib.metadata.version("gymnasium")
        metadata["ale_py"] = importlib.metadata.version("ale-py")
        metadata["numpy"] = np.__version__
        metadata["opencv"] = importlib.metadata.version("opencv-python-headless")
        metadata["rliable"] = importlib.metadata.version("rliable")
        metadata["matplotlib"] = importlib.metadata.version("matplotlib")
        metadata["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        metadata["commit"] = git.stdout.strip() if git.returncode == 0 else None
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
        metadata["git_dirty"] = bool(status.stdout.strip()) if status.returncode == 0 else None
        config_path = args.output_dir / "config.json"
        if not config_path.exists():
            config_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        metrics_path = args.output_dir / "metrics.csv"
        best_checkpoint_path = args.output_dir / "best.pt"
        eval_seed = args.eval_seed
        best_eval_return = validate_best_checkpoint(
            best_checkpoint_path,
            args.algorithm,
            args.eval_episodes,
            eval_seed,
        )

        if args.resume is not None:
            global_step = _load_checkpoint(
                args.resume,
                online,
                target,
                optimizer,
                action_count,
                args.algorithm,
                device,
            )
            if args.eval_only:
                _evaluate_checkpoint(
                    online,
                    target,
                    optimizer,
                    global_step,
                    action_count,
                    args.algorithm,
                    eval_seed,
                    args.eval_episodes,
                    metrics_path,
                    best_checkpoint_path,
                    device,
                    max_pool=not args.no_max_pool,
                )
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
            _evaluate_resume_baseline(
                online,
                target,
                optimizer,
                global_step,
                action_count,
                args.algorithm,
                eval_seed,
                args.eval_episodes,
                metrics_path,
                best_checkpoint_path,
                device,
                max_pool=not args.no_max_pool,
            )

        replay = FrameReplayBuffer(
            args.replay_capacity,
            args.seed,
            prioritized=args.replay_sampling == "prioritized",
            priority_alpha=args.priority_alpha,
            priority_epsilon=args.priority_epsilon,
            num_envs=args.num_envs,
            n_step=args.n_step,
        )
        final_step = _run_training(
            args,
            env,
            online,
            target,
            optimizer,
            replay,
            device,
            action_count,
            global_step,
            eval_seed,
            best_eval_return,
            metrics_path,
            best_checkpoint_path,
            held_out,
        )
    finally:
        env.close()
        if held_out is not None:
            held_out.close()

    print(f"Training finished at step {final_step}.")
    print(f"Checkpoint: {args.output_dir / 'latest.pt'}")
    print(f"Metrics: {args.output_dir / 'metrics.csv'}")


if __name__ == "__main__":
    main()
