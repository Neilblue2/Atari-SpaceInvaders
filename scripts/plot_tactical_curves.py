"""Plot the tactical-reward ablations side by side at a fixed step budget."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


ROOT = Path("runs/experiments")
CUT_FRAMES = 20_000_000  # 5M agent steps

GROUPS = [
    {
        "name": "Abl-5a  baseline",
        "exp": "Abl-5a",
        "color": "#257de0",
    },
    {
        "name": "Abl-5i  death-1 + dodge.02 + wave",
        "exp": "Abl-5i",
        "color": "#f47230",
    },
    {
        "name": "Abl-5j  death-2",
        "exp": "Abl-5j",
        "color": "#00b894",
    },
    {
        "name": "Abl-5k  death-2 + dodge.1 + wave",
        "exp": "Abl-5k",
        "color": "#f2a600",
    },
]


def load_curve(experiment: str):
    path = ROOT / experiment / "seed_0" / "eval_metrics.jsonl"
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = [row for row in rows if row["env_frames"] <= CUT_FRAMES]
    frames = np.array([row["env_frames"] for row in rows], dtype=float)
    means = np.array(
        [np.mean([episode["score"] for episode in row["episodes"]]) for row in rows],
        dtype=float,
    )
    return frames, means


def moving_average(values: np.ndarray, window: int = 3) -> np.ndarray:
    if len(values) < window:
        return values.copy()
    pad = window // 2
    padded = np.pad(values, pad, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def final_window_mean(means: np.ndarray, window: int = 5) -> float:
    return float(np.mean(means[-window:]))


def main() -> None:
    fig, ax = plt.subplots(figsize=(11.0, 5.9), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    table_lines = []
    for group in GROUPS:
        frames, raw = load_curve(group["exp"])
        smoothed = moving_average(raw)
        color = group["color"]

        ax.plot(
            frames,
            raw,
            color=color,
            linewidth=0.8,
            alpha=0.16,
            solid_capstyle="round",
            zorder=2,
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
        table_lines.append(f"{group['name'].split()[0]}  {final_window_mean(raw):.0f}")

    ax.axhline(134.8, color="#c2c2c2", linewidth=0.8, zorder=0)
    ax.text(
        0.3e6,
        148,
        "random policy IQM 134.8",
        color="#666666",
        fontsize=7.5,
        ha="left",
        va="bottom",
    )

    ax.set_xlim(0, CUT_FRAMES)
    ax.set_ylim(0, 1100)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1e6:.0f}M"))
    ax.set_xticks([0, 5e6, 10e6, 15e6, 20e6])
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
        "Tactical reward ablations — 5M-step comparison",
        color="#191919",
        fontsize=12.5,
        fontweight="bold",
        loc="left",
        pad=22,
    )
    ax.text(
        0,
        1.035,
        "DQN, n=1 · 10 evaluation episodes per point · thin: raw eval means · "
        "thick: 3-point moving average · all curves cut at 5M agent steps (20M env frames)",
        transform=ax.transAxes,
        color="#666666",
        fontsize=7.8,
        ha="left",
        va="bottom",
    )

    legend = ax.legend(
        loc="upper left",
        frameon=False,
        fontsize=8.2,
        handlelength=2.2,
        labelcolor="#191919",
        borderaxespad=1.0,
    )
    for line in legend.get_lines():
        line.set_linewidth(2.0)

    table_text = "mean of last 5 evals\n" + "\n".join(table_lines)
    ax.text(
        0.985,
        0.97,
        table_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        family="monospace",
        color="#191919",
        bbox=dict(
            boxstyle="round,pad=0.45",
            facecolor="#ffffff",
            edgecolor="#e7e7e7",
            linewidth=0.8,
        ),
        zorder=6,
    )

    fig.tight_layout()
    output = ROOT / "learning_curves_tactical_5m.png"
    fig.savefig(output, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
