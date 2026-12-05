from __future__ import annotations

import csv
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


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


def _invader_pixel_count(frame: np.ndarray) -> int:
    if frame.shape != (210, 160, 3):
        raise ValueError(
            f"Expected an RGB Atari frame of shape (210, 160, 3), got {frame.shape}."
        )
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
    lives_lost: int = 0
    action_counts: tuple[int, ...] = ()
    lives_remaining: int = 0


def ensure_metrics_schema(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return

    with path.open("r", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        old_fields = reader.fieldnames
        if old_fields == list(METRIC_FIELDS):
            return
        if old_fields is None or not set(old_fields).issubset(METRIC_FIELDS):
            raise ValueError(f"Unexpected metrics CSV columns in {path}: {old_fields}")

    with tempfile.TemporaryDirectory(
        prefix=".metrics-migration-",
        dir=path.parent,
    ) as temp_dir:
        temporary_path = Path(temp_dir) / path.name
        with path.open("r", newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            with temporary_path.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as destination:
                writer = csv.DictWriter(destination, fieldnames=METRIC_FIELDS)
                writer.writeheader()
                for row in reader:
                    writer.writerow(
                        {field: row.get(field, "") or "" for field in METRIC_FIELDS}
                    )
        os.replace(temporary_path, path)


def append_evaluation_results(
    path: Path,
    step: int,
    results: list[EvaluationResult],
    epsilon: float = 0.05,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ensure_metrics_schema(path)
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
                    "epsilon": epsilon,
                    "fps": "",
                }
            )
