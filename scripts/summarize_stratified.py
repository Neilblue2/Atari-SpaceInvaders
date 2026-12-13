"""Stratified bootstrap summary over training seeds and test episodes.

Expects one JSON per (experiment, training seed), produced by
``scripts/evaluate_suite.py`` with a test seed set that was never used for
checkpoint selection. The default naming convention is::

    runs/experiments/eval_test_<experiment>_seed<training_seed>.json

Each file must contain ``per_episode_scores`` in the same episode order (the
evaluation suite uses the same test seeds for every run).

Usage:
    python -m scripts.summarize_stratified \
        --experiments Abl-5a Abl-5i --reps 5000
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from rliable import metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path, default=Path("runs/experiments")
    )
    parser.add_argument("--experiments", nargs="+", required=True)
    parser.add_argument(
        "--pattern",
        default="eval_test_{experiment}_seed*.json",
        help="Glob pattern relative to --results-dir; {experiment} is expanded.",
    )
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--reps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/experiments/stratified_summary.json"),
    )
    return parser.parse_args()


def load_matrix(results_dir: Path, pattern: str, experiment: str) -> np.ndarray:
    paths = sorted(glob.glob(str(results_dir / pattern.format(experiment=experiment))))
    if not paths:
        raise FileNotFoundError(
            f"No result files for {experiment} matching {pattern}"
        )
    rows = []
    lengths = set()
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        record = data.get(experiment) or next(iter(data.values()))
        scores = np.asarray(record["per_episode_scores"], dtype=float)
        rows.append(scores)
        lengths.add(len(scores))
    if len(lengths) != 1:
        raise ValueError(
            f"{experiment}: result files have different episode counts {lengths}"
        )
    return np.vstack(rows)


def iqm(values: np.ndarray) -> float:
    return float(metrics.aggregate_iqm(values))


def stratified_bootstrap_iqm(
    matrix: np.ndarray, reps: int, rng: np.random.Generator
) -> np.ndarray:
    n_seeds, n_episodes = matrix.shape
    samples = np.empty(reps, dtype=float)
    for rep in range(reps):
        seed_indices = rng.integers(0, n_seeds, n_seeds)
        values = np.concatenate(
            [
                matrix[seed, rng.integers(0, n_episodes, n_episodes)]
                for seed in seed_indices
            ]
        )
        samples[rep] = iqm(values)
    return samples


def paired_stratified_bootstrap(
    baseline: np.ndarray,
    other: np.ndarray,
    reps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n_seeds, n_episodes = baseline.shape
    samples = np.empty(reps, dtype=float)
    for rep in range(reps):
        seed_indices = rng.integers(0, n_seeds, n_seeds)
        base_values = []
        other_values = []
        for seed in seed_indices:
            episode_indices = rng.integers(0, n_episodes, n_episodes)
            base_values.append(baseline[seed, episode_indices])
            other_values.append(other[seed, episode_indices])
        samples[rep] = iqm(np.concatenate(other_values)) - iqm(
            np.concatenate(base_values)
        )
    return samples


def main() -> None:
    args = parse_args()
    if args.reps <= 0:
        raise ValueError("--reps must be positive.")

    matrices = {
        experiment: load_matrix(args.results_dir, args.pattern, experiment)
        for experiment in args.experiments
    }
    for experiment, matrix in matrices.items():
        if matrix.shape[1] < 2:
            raise ValueError(f"{experiment}: need at least 2 test episodes.")

    rng = np.random.default_rng(args.seed)
    summary = {}
    print(f"{'method':<10} {'seeds':>5} {'episodes':>8} {'pooled IQM':>11} "
          f"{'95% CI':>18} {'mean':>8} {'per-seed IQM'}")
    for experiment, matrix in matrices.items():
        samples = stratified_bootstrap_iqm(matrix, args.reps, rng)
        ci = np.percentile(samples, [2.5, 97.5])
        per_seed = [iqm(matrix[index]) for index in range(matrix.shape[0])]
        summary[experiment] = {
            "training_seeds": int(matrix.shape[0]),
            "test_episodes": int(matrix.shape[1]),
            "pooled_iqm": iqm(matrix),
            "pooled_iqm_ci95": [float(ci[0]), float(ci[1])],
            "mean": float(matrix.mean()),
            "per_seed_iqm": per_seed,
        }
        print(
            f"{experiment:<10} {matrix.shape[0]:>5} {matrix.shape[1]:>8} "
            f"{summary[experiment]['pooled_iqm']:>11.1f} "
            f"[{ci[0]:>7.1f}, {ci[1]:>7.1f}] {matrix.mean():>8.1f} "
            f"{[round(v, 1) for v in per_seed]}"
        )

    baseline_name = args.baseline or args.experiments[0]
    baseline_matrix = matrices[baseline_name]
    summary["comparisons"] = {}
    print(f"\npaired stratified bootstrap vs {baseline_name}:")
    for experiment, matrix in matrices.items():
        if experiment == baseline_name:
            continue
        if matrix.shape != baseline_matrix.shape:
            print(
                f"  {experiment}: skipped (shape {matrix.shape} != "
                f"{baseline_matrix.shape})"
            )
            continue
        samples = paired_stratified_bootstrap(
            baseline_matrix, matrix, args.reps, rng
        )
        ci = np.percentile(samples, [2.5, 97.5])
        point = iqm(matrix) - iqm(baseline_matrix)
        summary["comparisons"][experiment] = {
            "baseline": baseline_name,
            "iqm_difference": point,
            "iqm_difference_ci95": [float(ci[0]), float(ci[1])],
            "probability_of_improvement": float((samples > 0).mean()),
        }
        print(
            f"  {experiment}: IQM diff {point:+.1f} "
            f"[{ci[0]:+.1f}, {ci[1]:+.1f}], "
            f"P(improvement)={summary['comparisons'][experiment]['probability_of_improvement']:.2f}"
        )

    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
