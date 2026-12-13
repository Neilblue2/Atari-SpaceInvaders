"""Summarize per-seed evaluation logs produced by run_experiments.py."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from rliable import metrics


def bootstrap_iqm_interval(values: np.ndarray, reps: int, rng: np.random.Generator) -> list[float]:
    indices = rng.integers(0, len(values), size=(reps, len(values)))
    estimates = np.asarray([metrics.aggregate_iqm(values[index]) for index in indices])
    return np.percentile(estimates, [2.5, 97.5]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("runs/experiments"))
    parser.add_argument("--reps", type=int, default=2000)
    args = parser.parse_args()
    if args.reps <= 0:
        parser.error("--reps must be positive.")
    if not args.directory.is_dir():
        parser.error(f"Experiment directory does not exist: {args.directory}")
    scores = {}
    seed_ids = {}
    action_meanings_by_experiment = {}
    summary = {}
    curves = {}
    for experiment in sorted(args.directory.iterdir()):
        if not experiment.is_dir():
            continue
        seeds = []
        run_seed_ids = []
        thresholds = {}
        best = []
        elapsed = []
        behaviors = []
        run_curves = []
        biases = []
        td_errors = []
        commits = []
        for seed in sorted(experiment.glob("seed_*")):
            log = seed / "eval_metrics.jsonl"
            if not log.exists():
                continue
            records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
            records.sort(key=lambda item: item["env_frames"])
            if not records:
                continue
            run_curves.append(records)
            biases.append(records[-1].get("q_bias"))
            td_errors.append(records[-1].get("mean_abs_td_error"))
            config = seed / "config.json"
            config_data = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
            commits.append(config_data.get("commit"))
            if config_data.get("action_meanings"):
                action_meanings_by_experiment[experiment.name] = config_data["action_meanings"]
            episodes = [episode for record in records[-5:] for episode in record["episodes"]]
            if len(episodes) != 50:
                raise ValueError(f"{log} does not contain 50 final evaluation episodes")
            seeds.append([episode["score"] for episode in episodes])
            run_seed_ids.append(seed.name)
            best.append(max(np.mean([ep["score"] for ep in record["episodes"]]) for record in records))
            elapsed.append(records[-1]["elapsed_seconds"] / 3600)
            behaviors.extend(episodes)
            for threshold in (350, 500):
                means = [np.mean([ep["score"] for ep in record["episodes"]]) for record in records]
                reached = next((records[i]["env_frames"] for i in range(2, len(records)) if all(x > threshold for x in means[i-2:i+1])), None)
                thresholds.setdefault(str(threshold), []).append(reached)
        if not seeds:
            continue
        if len(set(tuple(items) for items in action_meanings_by_experiment.values())) > 1:
            raise ValueError("Action meanings differ across experiment configurations.")
        if len(seeds) != 3:
            print(
                f"Skipping {experiment.name}: {len(seeds)} complete seed(s), "
                "need 3 (partial screening runs are evaluated separately).",
                file=sys.stderr,
            )
            continue
        values = np.array(seeds, dtype=float)
        scores[experiment.name] = values
        seed_ids[experiment.name] = run_seed_ids
        curves[experiment.name] = run_curves
        interval = bootstrap_iqm_interval(
            values, args.reps, np.random.default_rng(202600)
        )
        actions = np.sum([ep["action_counts"] for ep in behaviors], axis=0)
        total = max(int(actions.sum()), 1)
        action_meanings = action_meanings_by_experiment.get(
            experiment.name,
            ["NOOP", "FIRE", "RIGHT", "LEFT", "RIGHTFIRE", "LEFTFIRE"],
        )
        fire_indices = [index for index, name in enumerate(action_meanings) if "FIRE" in name]
        move_indices = [index for index, name in enumerate(action_meanings) if "FIRE" not in name]
        lives = sum(
            ep["lives_lost"] + ep.get("lives_remaining", 0)
            for ep in behaviors
        )
        summary[experiment.name] = {"iqm": float(metrics.aggregate_iqm(values)), "iqm_ci": np.asarray(interval).reshape(2).tolist(),
            "steps_to_threshold": thresholds, "best_mean_score": float(np.mean(best)), "mean_hours": float(np.mean(elapsed)),
            "mean_raw_score": float(np.mean(values)), "score_per_life": float(np.sum(values) / lives) if lives else None,
            "mean_survival_steps": float(
                np.mean([
                    ep["length"] / max(1, ep["lives_lost"] + ep.get("lives_remaining", 0))
                    for ep in behaviors
                ])
            ),
            "action_frequencies": (actions / total).tolist(),
            "fire_fraction": float(actions[fire_indices].sum() / total),
            "move_noop_fraction": float(actions[move_indices].sum() / total),
            "q_bias": float(np.mean([x for x in biases if x is not None])) if any(x is not None for x in biases) else None,
            "mean_abs_td_error": float(np.mean([x for x in td_errors if x is not None])) if any(x is not None for x in td_errors) else None,
            "commits": commits}
    comparisons = {}
    pairs = {"double": ("Exp-2", "Exp-1"), "dueling": ("Exp-3", "Exp-1"),
             "per": ("Abl-1b", "Exp-3"), "is": ("Abl-1b", "Abl-1c"),
             "max_pool": ("Abl-2a", "Exp-3"), "no_episodic_life": ("Abl-3a", "Exp-3"),
             "n_step": ("Abl-4", "Abl-5a"),
             "reward_magnitude": ("Abl-5a", "Exp-1"),
             "reward_shaping": ("Abl-5b", "Exp-1"),
             "reward_both": ("Abl-5c", "Exp-1"),
             "shaping_on_magnitude": ("Abl-5c", "Abl-5a"),
             "shaping_weight_magnitude": ("Abl-5d", "Abl-5c"),
             "shaping_weight_sign": ("Abl-5e", "Abl-5b"),
             "shaping_low_magnitude": ("Abl-5d", "Abl-5a"),
             "survival_bonus": ("Abl-5f", "Abl-5a"),
             "wave_clear": ("Abl-5g", "Abl-5a"),
             "death_penalty": ("Abl-5h", "Abl-5a"),
             "tactical": ("Abl-5i", "Abl-5a"),
             "death_penalty_2": ("Abl-5j", "Abl-5h"),
             "tactical_death2": ("Abl-5k", "Abl-5i")}
    rng = np.random.default_rng(202600)
    def bootstrap_effect(terms):
        estimate = sum(weight * metrics.aggregate_iqm(scores[name]) for name, weight in terms)
        reference_seeds = seed_ids[terms[0][0]]
        if any(seed_ids[name] != reference_seeds for name, _ in terms[1:]):
            raise ValueError("Compared experiments must use the same seed set.")
        samples = []
        for _ in range(args.reps):
            value = 0.0
            indices = rng.integers(0, len(reference_seeds), size=len(reference_seeds))
            for name, weight in terms:
                data = scores[name]
                value += weight * metrics.aggregate_iqm(data[indices])
            samples.append(value)
        return float(estimate), np.percentile(samples, [2.5, 97.5]).tolist()

    for name, (a, b) in pairs.items():
        if a in scores and b in scores:
            difference, ci = bootstrap_effect([(a, 1), (b, -1)])
            comparisons[name] = {"iqm_difference": difference, "ci": ci,
                                 "probability_of_improvement": float(metrics.probability_of_improvement(scores[a], scores[b]))}

    import matplotlib.pyplot as plt
    for filename, names, field in [
        ("learning_curves.png", ["Exp-1", "Exp-2", "Exp-3"], "score"),
        ("ablation_curves.png", ["Exp-3", "Abl-1b", "Abl-1c", "Abl-2a", "Abl-3a"], "score"),
        ("reward_curves.png", ["Exp-1", "Abl-4", "Abl-5a", "Abl-5b", "Abl-5c", "Abl-5d", "Abl-5e", "Abl-5f", "Abl-5g", "Abl-5h", "Abl-5i", "Abl-5j", "Abl-5k"], "score"),
        ("q_bias_curves.png", ["Exp-1", "Exp-2", "Exp-3"], "q_bias")]:
        fig, ax = plt.subplots()
        for name in names:
            if name not in curves:
                continue
            by_frame = {}
            for records in curves[name]:
                for record in records:
                    value = np.mean([ep["score"] for ep in record["episodes"]]) if field == "score" else record.get(field)
                    if value is not None:
                        by_frame.setdefault(record["env_frames"], []).append(value)
            if by_frame:
                frames = sorted(by_frame)
                ax.plot(frames, [np.mean(by_frame[frame]) for frame in frames], label=name)
        ax.set_xlabel("Environment frames")
        ax.set_ylabel("Mean raw score" if field == "score" else "Mean Q bias")
        if ax.lines:
            ax.legend()
            fig.tight_layout()
            fig.savefig(args.directory / filename, dpi=160)
        plt.close(fig)
    output = args.directory / "summary.json"
    random_path = args.directory / "random.json"
    random_summary = None
    if random_path.exists():
        episodes = json.loads(random_path.read_text(encoding="utf-8"))["episodes"]
        values = np.array([episode["score"] for episode in episodes], dtype=float)
        random_summary = {"iqm": float(metrics.aggregate_iqm(values)), "mean": float(values.mean()), "episodes": len(values)}
    output.write_text(json.dumps({"experiments": summary, "comparisons": comparisons, "random": random_summary}, indent=2), encoding="utf-8")
    lines = ["# Space Invaders experiment summary", "", "## Experiments", "",
             "| Experiment | Commit | IQM (95% CI) | Frames to 350 / 500 | Best mean score | Q bias | Hours |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    def fmt(value):
        return "N/A" if value is None else f"{value:.3f}"
    for name, item in summary.items():
        threshold = item["steps_to_threshold"]
        lines.append(f"| {name} | {', '.join(str(x) for x in item['commits'])} | {fmt(item['iqm'])} [{fmt(item['iqm_ci'][0])}, {fmt(item['iqm_ci'][1])}] | {threshold.get('350')} / {threshold.get('500')} | {fmt(item['best_mean_score'])} | {fmt(item['q_bias'])} | {fmt(item['mean_hours'])} |")
    lines += ["", "## Comparisons", "", "| Comparison | IQM difference | 95% CI | P(X > Y) |", "| --- | --- | --- | --- |"]
    for name, item in comparisons.items():
        lines.append(f"| {name} | {fmt(item['iqm_difference'])} | [{fmt(item['ci'][0])}, {fmt(item['ci'][1])}] | {fmt(item.get('probability_of_improvement'))} |")
    lines += ["", "## Behavior and TD error", "", "| Experiment | Mean score | Score per life | Episode steps | FIRE fraction | Move / NOOP fraction | Absolute TD error |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, item in summary.items():
        lines.append(f"| {name} | {fmt(item['mean_raw_score'])} | {fmt(item['score_per_life'])} | {fmt(item['mean_survival_steps'])} | {fmt(item['fire_fraction'])} | {fmt(item['move_noop_fraction'])} | {fmt(item['mean_abs_td_error'])} |")
    if random_summary is not None:
        lines += ["", f"Random policy IQM {fmt(random_summary['iqm'])} across {random_summary['episodes']} episodes."]
    (args.directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
