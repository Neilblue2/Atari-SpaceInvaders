import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.metrics import (
    METRIC_FIELDS,
    EvaluationResult,
    WaveTracker,
    append_evaluation_results,
    ensure_metrics_schema,
)


def frame_with_playfield_pixels(pixel_count: int) -> np.ndarray:
    frame = np.zeros((210, 160, 3), dtype=np.uint8)
    playfield = frame[25:140].reshape(-1, 3)
    playfield[:pixel_count] = (1, 1, 1)
    return frame


class WaveTrackerTests(unittest.TestCase):
    def test_counts_new_wave_after_empty_playfield_and_reformation(self) -> None:
        tracker = WaveTracker()
        tracker.reset(frame_with_playfield_pixels(1_000), lives=3)

        for _ in range(3):
            tracker.update(frame_with_playfield_pixels(0), lives=3)
        tracker.update(frame_with_playfield_pixels(700), lives=3)

        self.assertEqual(tracker.wave, 2)

    def test_life_loss_and_terminal_state_do_not_count_as_new_wave(self) -> None:
        tracker = WaveTracker()
        tracker.reset(frame_with_playfield_pixels(1_000), lives=3)

        for _ in range(3):
            tracker.update(frame_with_playfield_pixels(0), lives=3)
        tracker.update(frame_with_playfield_pixels(700), lives=2)
        self.assertEqual(tracker.wave, 1)

        for _ in range(3):
            tracker.update(frame_with_playfield_pixels(0), lives=2)
        tracker.update(frame_with_playfield_pixels(1_000), lives=2, done=True)
        self.assertEqual(tracker.wave, 1)

    def test_metrics_schema_migration_preserves_existing_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "metrics.csv"
            path.write_text(
                "step,kind,episode,return,length,epsilon,fps\n"
                "100,eval,1,25,40,0,120\n",
                encoding="utf-8",
            )

            ensure_metrics_schema(path)

            with path.open(newline="", encoding="utf-8") as metrics_file:
                reader = csv.DictReader(metrics_file)
                self.assertEqual(reader.fieldnames, list(METRIC_FIELDS))
                row = next(reader)
            self.assertEqual(row["return"], "25")
            self.assertEqual(row["max_wave"], "")

    def test_evaluation_rows_record_max_wave(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "metrics.csv"
            append_evaluation_results(
                path,
                step=5_000_000,
                results=[EvaluationResult(score=600.0, length=800, max_wave=2)],
            )

            with path.open(newline="", encoding="utf-8") as metrics_file:
                row = next(csv.DictReader(metrics_file))
            self.assertEqual(row["kind"], "eval")
            self.assertEqual(row["max_wave"], "2")


if __name__ == "__main__":
    unittest.main()
