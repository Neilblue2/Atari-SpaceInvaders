"""Plot evaluation-score learning curves for Exp-1 vs Abl-5a vs Abl-5g."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


ROOT = Path("runs/experiments")

GROUPS = [
    {
        "name": "Exp-1 (sign, 3 seeds)",
        "exp": "Exp-1",
        "seeds": [0, 1, 2],
        "color": "#257de0",
        "label_xy": (40.8e6, 745),
    },
    {
        "name": "Abl-5a (magnitude, 1 seed)",
        "exp": "Abl-5a",
        "seeds": [0],
        "color": "#f47230",
        "label_xy": (40.8e6, 555),
    },
    {
        "name": "Abl-5g (magnitude + wave, 1 seed)",
        "exp": "Abl-5g",
        "seeds": [0],
        "color": "#00b894",
        "label_xy": (36.8e6, 760),
    },
]


def load_curve(experiment: str, seed: int):
    path = ROOT / experiment / f"seed_{seed}" / "eval_metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    frames = np.array([row["env_frames"] for row in rows], dtype=float)
    means = np.array(
        [np.mean([episode["score"] for episode in row["episodes"]]) for row in rows],
        dtype=float,
    )
    return frames, means


def moving_average(values: np.ndarray, window: int = 3) -> np.ndarray:
    if window <= 1 or len(values) < window:
        return values.copy()
    pad = window // 2
    padded = np.pad(values, pad, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def main() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    for group in GROUPS:
        curves = [load_curve(group["exp"], seed) for seed in group["seeds"]]
        frames = curves[0][0]
        raw_means = np.vstack([curve[1] for curve in curves])

        if len(curves) == 1:
            raw = raw_means[0]
            smoothed = moving_average(raw)
            band = None
            raw_x = frames
        else:
            raw = raw_means.mean(axis=0)
            per_seed_smoothed = np.vstack([moving_average(row) for row in raw_means])
            smoothed = per_seed_smoothed.mean(axis=0)
            band = per_seed_smoothed.std(axis=0, ddof=1)
            raw_x = frames

        color = group["color"]
        ax.plot(
            raw_x,
            raw,
            color=color,
            linewidth=0.8,
            alpha=0.18,
            solid_capstyle="round",
            zorder=2,
        )
        if band is not None:
            ax.fill_between(
                frames,
                smoothed - band,
                smoothed + band,
                color=color,
                alpha=0.10,
                linewidth=0,
                zorder=1,
            )
        ax.plot(
            frames,
            smoothed,
            color=color,
            linewidth=2.0,
            solid_capstyle="round",
            solid_joinstyle="round",
            label=group["name"],
            zorder=3,
        )
        ax.plot(
            frames[-1],
            smoothed[-1],
            marker="o",
            markersize=4.2,
            color=color,
            markeredgecolor="#ffffff",
            markeredgewidth=1.2,
            zorder=4,
        )
        ax.annotate(
            group["name"].split(" (")[0],
            xy=(frames[-1], smoothed[-1]),
            xytext=group["label_xy"],
            color="#191919",
            fontsize=8.5,
            ha="left",
            va="center",
            arrowprops=dict(
                arrowstyle="-",
                color="#c2c2c2",
                linewidth=0.8,
                shrinkA=2,
                shrinkB=2,
            ),
            zorder=5,
        )

    ax.axhline(
        134.8,
        color="#c2c2c2",
        linewidth=0.8,
        zorder=0,
    )
    ax.text(
        0.4e6,
        148,
        "random policy IQM 134.8",
        color="#666666",
        fontsize=7.5,
        ha="left",
        va="bottom",
    )

    ax.set_xlim(0, 45e6)
    ax.set_ylim(0, 1100)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1e6:.0f}M"))
    ax.set_xticks([0, 10e6, 20e6, 30e6, 40e6])
    ax.set_yticks([0, 200, 400, 600, 800, 1000])

    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8, zorder=0)
    ax.grid(axis="x", visible=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors="#666666", labelsize=8.5, length=0)
    ax.set_xlabel("Environment frames", color="#666666", fontsize=9)
    ax.set_ylabel("Evaluation score (raw)", color="#666666", fontsize=9)

    ax.set_title(
        "Space Invaders DQN: evaluation score during training",
        color="#191919",
        fontsize=12.5,
        fontweight="semibold",
        loc="left",
        pad=22,
    )
    ax.text(
        0,
        1.035,
        "DQN, n=1 · 10 evaluation episodes per point · thin lines: raw eval means · "
        "thick lines: 3-point moving average · blue band: ±1 seed std (Exp-1)",
        transform=ax.transAxes,
        color="#666666",
        fontsize=7.8,
        ha="left",
        va="bottom",
    )

    legend = ax.legend(
        loc="upper left",
        frameon=False,
        fontsize=8.5,
        handlelength=2.2,
        labelcolor="#191919",
        borderaxespad=1.2,
    )
    for line in legend.get_lines():
        line.set_linewidth(2.0)

    fig.tight_layout()
    output = ROOT / "learning_curves_shaping.png"
    fig.savefig(output, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
