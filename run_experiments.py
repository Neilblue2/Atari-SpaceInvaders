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
    # Ablations use Dueling (Exp-3) as the base. Abl-1a (uniform control) is
    # Exp-3 itself, so it is not listed separately.
    "Abl-1b": ["--algorithm", "dueling-dqn", "--replay-sampling", "prioritized"],
    "Abl-1c": ["--algorithm", "dueling-dqn", "--replay-sampling", "prioritized", "--no-is"],
    "Abl-2a": ["--algorithm", "dueling-dqn", "--no-max-pool"],
    "Abl-3a": ["--algorithm", "dueling-dqn", "--no-episodic-life"],
    # v2 screening variants; Dueling (Exp-3) is the base.
    "V2-nstep3": ["--algorithm", "dueling-dqn", "--n-step", "3"],
    "V2-rmsprop": ["--algorithm", "dueling-dqn", "--optimizer", "rmsprop"],
    "V2-adam-eps": ["--algorithm", "dueling-dqn", "--adam-eps", "1e-8"],
    # Reward ablations. Exp-1 (sign, n=1) is the historical baseline. All
    # reward-shaping controls keep n=1; only Abl-4 changes the return length to
    # isolate the n-step effect on the magnitude-reward base (Abl-5a).
    "Abl-4": [
        "--algorithm", "dqn", "--n-step", "3",
        "--reward-mode", "magnitude", "--reward-scale", "10",
        "--reward-clip", "30",
    ],
    "Abl-5a": [
        "--algorithm", "dqn",
        "--reward-mode", "magnitude", "--reward-scale", "10",
        "--reward-clip", "30",
    ],
    "Abl-5b": [
        "--algorithm", "dqn",
        "--shaping", "invaders", "--shaping-weight", "0.5",
    ],
    "Abl-5c": [
        "--algorithm", "dqn",
        "--reward-mode", "magnitude", "--reward-scale", "10",
        "--reward-clip", "30",
        "--shaping", "invaders", "--shaping-weight", "0.5",
    ],
    # Lower shaping weight: the 0.5 per-kill bonus dominates cheap kills and
    # shortens episodes, so test a 5x smaller bonus on both reward bases.
    "Abl-5d": [
        "--algorithm", "dqn",
        "--reward-mode", "magnitude", "--reward-scale", "10",
        "--reward-clip", "30",
        "--shaping", "invaders", "--shaping-weight", "0.1",
    ],
    "Abl-5e": [
        "--algorithm", "dqn",
        "--shaping", "invaders", "--shaping-weight", "0.1",
    ],
    # Death-diagnosis follow-ups on the magnitude base (Abl-5a). Abl-5f adds a
    # dense survival bonus; Abl-5g rewards clearing a wave (potential-based).
    "Abl-5f": [
        "--algorithm", "dqn",
        "--reward-mode", "magnitude", "--reward-scale", "10",
        "--reward-clip", "30",
        "--survival-bonus", "0.02",
    ],
    "Abl-5g": [
        "--algorithm", "dqn",
        "--reward-mode", "magnitude", "--reward-scale", "10",
        "--reward-clip", "30",
        "--shaping", "wave", "--shaping-weight", "1.0",
    ],
    # Phoenix-style death penalty on the magnitude base (Abl-5a).
    "Abl-5h": [
        "--algorithm", "dqn",
        "--reward-mode", "magnitude", "--reward-scale", "10",
        "--reward-clip", "30",
        "--death-penalty", "1.0",
    ],
    # Full tactical reward: death penalty + TTC-gated dodge bonus + wave-clear
    # potential on the magnitude base (Abl-5a). The dodge bonus is a small hint
    # (0.02) to avoid rewarding combat avoidance.
    "Abl-5i": [
        "--algorithm", "dqn",
        "--reward-mode", "magnitude", "--reward-scale", "10",
        "--reward-clip", "30",
        "--death-penalty", "1.0",
        "--dodge-bonus", "0.02",
        "--shaping", "wave", "--shaping-weight", "1.0",
    ],
    # Stronger death penalty control (compare against Abl-5h at -1.0).
    "Abl-5j": [
        "--algorithm", "dqn",
        "--reward-mode", "magnitude", "--reward-scale", "10",
        "--reward-clip", "30",
        "--death-penalty", "2.0",
    ],
    # Full tactical with a stronger death penalty (-2.0) and a more salient
    # TTC-gated dodge bonus (0.1).
    "Abl-5k": [
        "--algorithm", "dqn",
        "--reward-mode", "magnitude", "--reward-scale", "10",
        "--reward-clip", "30",
        "--death-penalty", "2.0",
        "--dodge-bonus", "0.1",
        "--shaping", "wave", "--shaping-weight", "1.0",
    ],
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
        flags = EXPERIMENTS[experiment]
        expected_algorithm = flags[1]

        def flag_value(flag: str, default):
            return flags[flags.index(flag) + 1] if flag in flags else default

        expected_n_step = int(flag_value("--n-step", str(args.n_step)))
        expected_optimizer = flag_value("--optimizer", args.optimizer)
        learning_rate_value = flag_value("--learning-rate", args.learning_rate)
        expected_learning_rate = (
            float(learning_rate_value) if learning_rate_value is not None else None
        )
        expected_adam_eps = float(
            flag_value("--adam-eps", str(args.adam_eps))
        )
        expected_reward_mode = flag_value("--reward-mode", "sign")
        expected_reward_scale = float(flag_value("--reward-scale", "10"))
        clip_value = flag_value("--reward-clip", None)
        expected_reward_clip = None if clip_value is None else float(clip_value)
        expected_shaping = flag_value("--shaping", "none")
        expected_shaping_weight = float(flag_value("--shaping-weight", "0.5"))
        expected_survival_bonus = float(flag_value("--survival-bonus", "0"))
        expected_death_penalty = float(flag_value("--death-penalty", "0"))
        expected_dodge_bonus = float(flag_value("--dodge-bonus", "0"))
        expected_eval_seed = int(flag_value("--eval-seed", str(args.eval_seed)))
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
            "replay_sampling": "prioritized" if "--replay-sampling" in flags else "uniform",
            "no_is": "--no-is" in flags,
            "no_max_pool": "--no-max-pool" in flags,
            "no_episodic_life": "--no-episodic-life" in flags,
            "n_step": expected_n_step,
            "optimizer": expected_optimizer,
            "learning_rate": expected_learning_rate,
            "adam_eps": expected_adam_eps,
            "reward_mode": expected_reward_mode,
            "reward_scale": expected_reward_scale,
            "reward_clip": expected_reward_clip,
            "shaping": expected_shaping,
            "shaping_weight": expected_shaping_weight,
            "survival_bonus": expected_survival_bonus,
            "death_penalty": expected_death_penalty,
            "dodge_bonus": expected_dodge_bonus,
            "eval_seed": expected_eval_seed,
            "target_update_frequency": args.target_update_frequency,
        }
        # Older runs predate the v2 flags; their implicit defaults still match.
        config_defaults = {"n_step": 1, "optimizer": "adam",
                           "learning_rate": None, "adam_eps": 1.5e-4,
                           "reward_mode": "sign", "reward_scale": 10.0,
                           "reward_clip": None,
                           "shaping": "none", "shaping_weight": 0.5,
                           "survival_bonus": 0.0, "death_penalty": 0.0,
                           "dodge_bonus": 0.0, "eval_seed": 30_000}
        # Runs made before validation/test seeds were separated used
        # seed + 10000 internally; skip the eval_seed check if it is absent.
        mismatched = [
            key for key, value in expected_config.items()
            if not (key == "eval_seed" and "eval_seed" not in config)
            and config.get(key, config_defaults.get(key)) != value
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
    command = [sys.executable, "train_dqn.py",
               "--seed", str(seed), "--output-dir", str(output),
               "--total-steps", str(args.total_steps),
               "--eval-interval", str(args.eval_interval),
               "--eval-episodes", str(args.eval_episodes),
               "--eval-seed", str(args.eval_seed),
               "--replay-capacity", str(args.replay_capacity),
               "--learning-starts", str(args.learning_starts),
               "--batch-size", str(args.batch_size), "--device", args.device,
               "--num-envs", str(args.num_envs),
               "--held-out-count", str(args.held_out_count), "--held-out-horizon", str(args.held_out_horizon),
               "--q-bias-interval", str(args.q_bias_interval),
               "--n-step", str(args.n_step),
               "--optimizer", args.optimizer,
               "--adam-eps", str(args.adam_eps),
               "--target-update-frequency", str(args.target_update_frequency),
               "--train-frequency", "1", "--epsilon-anneal-steps", "500000",
               "--checkpoint-interval", str(checkpoint_interval),
               "--priority-beta-anneal-steps", str(args.total_steps), "--priority-epsilon", "0.01"]
    if args.learning_rate is not None:
        command.extend(["--learning-rate", str(args.learning_rate)])
    # Experiment-specific flags come last so they override the global defaults
    # above (e.g. a variant's --n-step 3 wins over the global --n-step 1).
    command.extend(EXPERIMENTS[experiment])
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
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=30_000,
        help=(
            "Validation seed for training-time evaluation and best-checkpoint "
            "selection. Use a different seed set for the final test."
        ),
    )
    parser.add_argument("--replay-capacity", type=int, default=500_000)
    parser.add_argument("--learning-starts", type=int, default=25_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--held-out-count", type=int, default=1000)
    parser.add_argument("--held-out-horizon", type=int, default=1000)
    parser.add_argument("--q-bias-interval", type=int, default=1_000_000)
    parser.add_argument("--n-step", type=int, default=1)
    parser.add_argument("--optimizer", choices=("adam", "rmsprop"), default="adam")
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--adam-eps", type=float, default=1.5e-4)
    parser.add_argument("--target-update-frequency", type=int, default=10_000)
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
    if args.n_step < 1:
        parser.error("--n-step must be at least 1.")
    if args.target_update_frequency <= 0:
        parser.error("--target-update-frequency must be positive.")
    if args.learning_rate is not None and args.learning_rate <= 0:
        parser.error("--learning-rate must be positive.")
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
