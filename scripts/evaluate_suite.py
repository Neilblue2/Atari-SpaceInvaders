"""Run a detailed 50-episode evaluation for several checkpoints.

All groups use the same evaluation seeds, so per-episode scores can be compared
as paired samples against a baseline. Besides raw score, this records kills,
points per kill, action mix, wave progress, dodge counts, and the cause of every
life loss (enemy fire vs. invasion).

Usage:
    python -m scripts.evaluate_suite --experiments Abl-5a Abl-5i Abl-5j Abl-5k
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from rliable import metrics

from scripts.danger import DodgeDetector, player_pixel_x
from scripts.diagnose_deaths import _detect_rows
from scripts.environment import make_env
from scripts.model import QNetwork

PLAYER_ROW = 185


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=0, help="Training seed.")
    parser.add_argument(
        "--checkpoint",
        choices=("latest", "best"),
        default="latest",
        help=(
            "Which checkpoint to evaluate. 'latest' is the fixed-budget final "
            "model; 'best' is selected on the training eval seed and is "
            "biased/step-varying."
        ),
    )
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--eval-seed", type=int, default=20_000)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/experiments/eval_suite_50ep.json"),
    )
    return parser.parse_args()


def load_network(
    experiment: str,
    seed: int,
    device: torch.device,
    checkpoint_name: str = "latest",
) -> QNetwork:
    checkpoint = torch.load(
        Path("runs/experiments")
        / experiment
        / f"seed_{seed}"
        / f"{checkpoint_name}.pt",
        map_location=device,
        weights_only=False,
    )
    network = QNetwork(
        int(checkpoint["action_count"]),
        dueling=checkpoint.get("algorithm") in ("dueling-dqn", "d3qn"),
    ).to(device)
    network.load_state_dict(checkpoint["online_state_dict"])
    network.eval()
    return network


def evaluate_group(
    experiment: str,
    training_seed: int,
    network: QNetwork,
    device: torch.device,
    episodes: int,
    eval_seed: int,
    epsilon: float,
) -> dict:
    env = make_env(eval_seed, max_pool=True)
    rng = np.random.default_rng(eval_seed)
    detector = DodgeDetector(bonus=1.0, required_aligned=1)
    grayscale = np.empty((210, 160), dtype=np.uint8)

    per_episode = []
    death_records = []
    kill_values: Counter = Counter()

    for episode in range(episodes):
        observation, _ = env.reset(seed=eval_seed + episode)
        detector.reset()
        score = 0.0
        length = 0
        lives_lost = 0
        dodges = 0
        kills = 0
        wave = 1
        max_wave = 1
        action_counts = np.zeros(env.action_space.n, dtype=np.int64)
        previous_lives = env.unwrapped.ale.lives()
        previous_invaders = int(env.unwrapped.ale.getRAM()[17])
        done = False

        while not done:
            if rng.random() < epsilon:
                action = int(rng.integers(env.action_space.n))
            else:
                with torch.no_grad():
                    tensor = torch.as_tensor(
                        observation, device=device
                    ).unsqueeze(0).float().div_(255.0)
                    action = int(network(tensor).argmax(dim=1).item())
            action_counts[action] += 1

            observation, reward, terminated, truncated, _ = env.step(action)
            score += float(reward)
            length += 1

            invaders = int(env.unwrapped.ale.getRAM()[17])
            invaders_before = previous_invaders
            if invaders < previous_invaders:
                killed = previous_invaders - invaders
                kills += killed
                kill_values[round(float(reward), 1)] += killed
            elif invaders > previous_invaders:
                wave += 1
                max_wave = max(max_wave, wave)
            previous_invaders = invaders

            player_x = player_pixel_x(env.unwrapped.ale.getRAM())
            if detector.step(env.unwrapped.ale, player_x) > 0:
                dodges += 1

            lives = env.unwrapped.ale.lives()
            if lives < previous_lives:
                lives_lost += 1
                env.unwrapped.ale.getScreenGrayscale(grayscale)
                alien_lowest, _ = _detect_rows(grayscale)
                gap = PLAYER_ROW - alien_lowest if alien_lowest > 0 else None
                if invaders > invaders_before and invaders >= 36:
                    cause = "invasion"
                elif invaders > invaders_before:
                    cause = "invasion (partial reset)"
                elif gap is not None and gap <= 25:
                    cause = "invasion (low gap)"
                else:
                    cause = "enemy fire"
                death_records.append(
                    {
                        "experiment": experiment,
                        "episode": episode,
                        "invaders_before": invaders_before,
                        "invaders_after": invaders,
                        "alien_lowest_row": alien_lowest,
                        "gap": gap,
                        "cause": cause,
                    }
                )
            previous_lives = lives
            done = terminated or truncated

        lives_remaining = env.unwrapped.ale.lives()
        per_episode.append(
            {
                "score": score,
                "length": length,
                "lives_lost": lives_lost,
                "lives_remaining": lives_remaining,
                "lives_total": lives_lost + lives_remaining,
                "dodges": dodges,
                "kills": kills,
                "max_wave": max_wave,
                "action_counts": action_counts.tolist(),
            }
        )

    env.close()

    scores = np.array([ep["score"] for ep in per_episode], dtype=float)
    lengths = np.array([ep["length"] for ep in per_episode], dtype=float)
    lives = np.array([ep["lives_total"] for ep in per_episode], dtype=float)
    kills = np.array([ep["kills"] for ep in per_episode], dtype=float)
    dodges = np.array([ep["dodges"] for ep in per_episode], dtype=float)
    actions = np.sum([ep["action_counts"] for ep in per_episode], axis=0)
    total_actions = actions.sum()
    fire = actions[[1, 4, 5]].sum() / total_actions
    causes = Counter(record["cause"] for record in death_records)
    gaps = np.array(
        [record["gap"] for record in death_records if record["gap"] is not None],
        dtype=float,
    )
    total_kills = int(kills.sum())
    total_deaths = len(death_records)
    points_per_kill = float(scores.sum() / total_kills) if total_kills else None

    return {
        "experiment": experiment,
        "training_seed": training_seed,
        "episodes": episodes,
        "eval_seed": eval_seed,
        "score": {
            "mean": float(scores.mean()),
            "median": float(np.median(scores)),
            "iqm": float(metrics.aggregate_iqm(scores)),
            "std": float(scores.std()),
            "min": float(scores.min()),
            "max": float(scores.max()),
        },
        "length_mean": float(lengths.mean()),
        "lives_lost_mean": float(np.array([ep["lives_lost"] for ep in per_episode]).mean()),
        "score_per_life": float(scores.sum() / max(lives.sum(), 1)),
        "survival_steps_per_life": float(lengths.sum() / max(lives.sum(), 1)),
        "kills_total": total_kills,
        "kills_per_episode": float(kills.mean()),
        "points_per_kill": points_per_kill,
        "kill_values": {str(k): int(v) for k, v in sorted(kill_values.items())},
        "max_wave_mean": float(np.mean([ep["max_wave"] for ep in per_episode])),
        "max_wave_max": int(max(ep["max_wave"] for ep in per_episode)),
        "fire_fraction": float(fire),
        "action_frequencies": (actions / total_actions).tolist(),
        "dodges_total": int(dodges.sum()),
        "dodges_per_episode": float(dodges.mean()),
        "dodges_per_death": float(dodges.sum() / max(total_deaths, 1)),
        "deaths_total": total_deaths,
        "death_causes": dict(causes),
        "death_gap_median": float(np.median(gaps)) if len(gaps) else None,
        "per_episode_scores": scores.tolist(),
        "per_episode": per_episode,
        "death_records": death_records,
    }


def paired_comparison(baseline: dict, other: dict, reps: int = 5000) -> dict:
    base = np.array(baseline["per_episode_scores"])
    cur = np.array(other["per_episode_scores"])
    diff = cur - base
    rng = np.random.default_rng(2026)
    indices = rng.integers(0, len(diff), size=(reps, len(diff)))
    means = diff[indices].mean(axis=1)
    return {
        "mean_difference": float(diff.mean()),
        "median_difference": float(np.median(diff)),
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "fraction_episodes_better": float((diff > 0).mean()),
        "baseline_mean": float(base.mean()),
        "other_mean": float(cur.mean()),
    }


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )

    results = {}
    for experiment in args.experiments:
        network = load_network(experiment, args.seed, device, args.checkpoint)
        results[experiment] = evaluate_group(
            experiment,
            args.seed,
            network,
            device,
            args.episodes,
            args.eval_seed,
            args.epsilon,
        )
        print(f"finished {experiment}")

    baseline_name = args.experiments[0]
    for experiment in args.experiments[1:]:
        results[experiment]["paired_vs_baseline"] = paired_comparison(
            results[baseline_name], results[experiment]
        )

    args.output.write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(f"\nSaved {args.output}\n")

    print(
        f"{'group':<8} {'mean':>7} {'median':>7} {'IQM':>7} {'std':>6} "
        f"{'surv/life':>9} {'score/life':>10} {'fire':>5} {'dodge':>6} "
        f"{'deaths':>6} {'fire_death':>10}"
    )
    for experiment in args.experiments:
        r = results[experiment]
        fire_deaths = r["death_causes"].get("enemy fire", 0)
        print(
            f"{experiment:<8} {r['score']['mean']:>7.1f} {r['score']['median']:>7.0f} "
            f"{r['score']['iqm']:>7.1f} {r['score']['std']:>6.0f} "
            f"{r['survival_steps_per_life']:>9.0f} {r['score_per_life']:>10.1f} "
            f"{r['fire_fraction']:>5.3f} {r['dodges_per_episode']:>6.2f} "
            f"{r['deaths_total']:>6} {fire_deaths:>10}"
        )

    print("\npaired vs baseline:")
    for experiment in args.experiments[1:]:
        p = results[experiment]["paired_vs_baseline"]
        print(
            f"  {experiment}: mean diff {p['mean_difference']:+.1f}, "
            f"95% CI [{p['ci95'][0]:+.1f}, {p['ci95'][1]:+.1f}], "
            f"episodes better {p['fraction_episodes_better']*100:.0f}%"
        )


if __name__ == "__main__":
    main()
