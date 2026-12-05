"""Train a convolutional DQN agent on Atari Space Invaders."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import platform
import importlib.metadata
from dataclasses import asdict
import random
import time
from pathlib import Path

import numpy as np
from gymnasium.vector import AsyncVectorEnv, AutoresetMode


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
            next_observations, rewards, terminated, truncated, _ = env.step(actions)
            dones = np.logical_or(terminated, truncated)
            replay.add_batch(
                actions,
                np.sign(rewards),
                dones,
                np.asarray(next_observations),
            )
            episode_returns += rewards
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
                            gamma=0.99,
                            device=device,
                            double_dqn=args.algorithm in ("double-dqn", "d3qn"),
                            replay_sampling=args.replay_sampling,
                            priority_beta=priority_beta,
                            td_errors_out=td_errors,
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
                replay.start_episode(np.asarray(next_observations[env_id]), int(env_id))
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
        optimizer = torch.optim.Adam(online.parameters(), lr=1e-4, eps=1.5e-4)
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
        eval_seed = args.seed + 10_000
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
