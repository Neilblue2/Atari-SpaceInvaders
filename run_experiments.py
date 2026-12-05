"""Run the seven experiment configurations with a common budget."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

EXPERIMENTS = {
    "Exp-1": ["--algorithm", "dqn"],
    "Exp-2": ["--algorithm", "double-dqn"],
    "Exp-3": ["--algorithm", "dueling-dqn"],
    "Exp-4": ["--algorithm", "d3qn"],
    # Ablations use Dueling (Exp-3) as the base. Abl-1a (uniform control) is
    # Exp-3 itself, so it is not listed separately.
    "Abl-1b": ["--algorithm", "dueling-dqn", "--replay-sampling", "prioritized"],
    "Abl-1c": ["--algorithm", "dueling-dqn", "--replay-sampling", "prioritized", "--no-is"],
    "Abl-2a": ["--algorithm", "dueling-dqn", "--no-max-pool"],
    "Abl-3a": ["--algorithm", "dueling-dqn", "--no-episodic-life"],
}


def _run_one(
    experiment: str,
    seed: int,
    args: argparse.Namespace,
    checkpoint_interval: int,
) -> None:
    output = args.output_dir / experiment / f"seed_{seed}"
    resume_path = output / "latest.pt"
    config_path = output / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        expected_algorithm = EXPERIMENTS[experiment][1]
        expected_config = {
            "algorithm": expected_algorithm,
            "seed": seed,
            "total_steps": args.total_steps,
            "num_envs": args.num_envs,
            "replay_capacity": args.replay_capacity,
            "learning_starts": args.learning_starts,
            "batch_size": args.batch_size,
            "eval_interval": args.eval_interval,
            "checkpoint_interval": checkpoint_interval,
            "eval_episodes": args.eval_episodes,
            "held_out_count": args.held_out_count,
            "held_out_horizon": args.held_out_horizon,
            "replay_sampling": "prioritized" if "--replay-sampling" in EXPERIMENTS[experiment] else "uniform",
            "no_is": "--no-is" in EXPERIMENTS[experiment],
            "no_max_pool": "--no-max-pool" in EXPERIMENTS[experiment],
            "no_episodic_life": "--no-episodic-life" in EXPERIMENTS[experiment],
        }
        mismatched = [
            key for key, value in expected_config.items()
            if config.get(key) != value
        ]
        if mismatched:
            raise SystemExit(f"Existing run configuration does not match {experiment}, seed {seed}: {output}")
        if resume_path.exists():
            import torch

            checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
            if int(checkpoint["step"]) >= args.total_steps:
                print("Already complete", experiment, "seed", seed, flush=True)
                return
        else:
            # The run died before its first checkpoint (config exists but no
            # latest.pt). Restart it from scratch, discarding the partial
            # artifacts rather than aborting the whole batch.
            print(
                f"{experiment} seed {seed}: no checkpoint for incomplete run; "
                f"restarting from scratch.",
                flush=True,
            )
            for name in ("config.json", "metrics.csv", "eval_metrics.jsonl",
                         "best.pt", "latest.pt"):
                (output / name).unlink(missing_ok=True)
            for stale_checkpoint in output.glob("checkpoint_*.pt"):
                stale_checkpoint.unlink()
    elif output.exists() and any(output.iterdir()):
        raise SystemExit(f"Output contains files without run metadata: {output}")
    command = [sys.executable, "train_dqn.py", *EXPERIMENTS[experiment],
               "--seed", str(seed), "--output-dir", str(output),
               "--total-steps", str(args.total_steps),
               "--eval-interval", str(args.eval_interval),
               "--eval-episodes", str(args.eval_episodes),
               "--replay-capacity", str(args.replay_capacity),
               "--learning-starts", str(args.learning_starts),
               "--batch-size", str(args.batch_size), "--device", args.device,
               "--num-envs", str(args.num_envs),
               "--held-out-count", str(args.held_out_count), "--held-out-horizon", str(args.held_out_horizon),
               "--q-bias-interval", str(args.q_bias_interval),
               "--train-frequency", "1", "--epsilon-anneal-steps", "500000",
               "--checkpoint-interval", str(checkpoint_interval),
               "--priority-beta-anneal-steps", str(args.total_steps), "--priority-epsilon", "0.01"]
    if config_path.exists():
        command.extend(["--resume", str(resume_path)])
    print("Running", experiment, "seed", seed, flush=True)
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/experiments"))
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--total-steps", type=int, default=10_000_000)
    parser.add_argument("--eval-interval", type=int, default=200_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--replay-capacity", type=int, default=500_000)
    parser.add_argument("--learning-starts", type=int, default=25_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--held-out-count", type=int, default=1000)
    parser.add_argument("--held-out-horizon", type=int, default=1000)
    parser.add_argument("--q-bias-interval", type=int, default=1_000_000)
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of training runs to execute concurrently.",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.num_envs <= 0 or args.eval_interval <= 0 or args.total_steps <= 0:
        parser.error("--num-envs, --eval-interval, and --total-steps must be positive.")
    if args.parallel <= 0:
        parser.error("--parallel must be positive.")
    if args.q_bias_interval < 0:
        parser.error("--q-bias-interval must be non-negative (0 disables it).")
    if args.total_steps % args.num_envs:
        parser.error("--total-steps must be divisible by --num-envs.")
    checkpoint_interval = (
        (args.eval_interval + args.num_envs - 1) // args.num_envs
    ) * args.num_envs
    jobs = [
        (experiment, seed)
        for experiment in args.experiments
        for seed in args.seeds
    ]
    if args.parallel <= 1:
        for experiment, seed in jobs:
            _run_one(experiment, seed, args, checkpoint_interval)
        return

    from concurrent.futures import ThreadPoolExecutor, as_completed

    failures: list[tuple[str, int, BaseException]] = []
    with ThreadPoolExecutor(max_workers=args.parallel) as executor:
        futures = {
            executor.submit(_run_one, experiment, seed, args, checkpoint_interval): (
                experiment,
                seed,
            )
            for experiment, seed in jobs
        }
        for future in as_completed(futures):
            experiment, seed = futures[future]
            try:
                future.result()
            except BaseException as exc:
                print(f"FAILED {experiment} seed {seed}: {exc}", flush=True)
                failures.append((experiment, seed, exc))
    if failures:
        raise SystemExit(
            f"{len(failures)} run(s) failed: "
            + "; ".join(f"{e} seed {s}: {exc}" for e, s, exc in failures)
        )


if __name__ == "__main__":
    main()
