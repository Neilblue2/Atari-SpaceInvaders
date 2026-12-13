import unittest
from unittest.mock import patch

import numpy as np

from scripts.danger import DodgeDetector, player_pixel_x


class FakeALE:
    def getScreenGrayscale(self, buf: np.ndarray) -> None:
        buf[:] = 0


class DangerTests(unittest.TestCase):
    def test_player_pixel_x_mapping(self) -> None:
        ram = np.zeros(128, dtype=np.uint8)
        ram[28] = 35
        self.assertAlmostEqual(player_pixel_x(ram), 89.8, places=1)
        ram[28] = 61
        self.assertAlmostEqual(player_pixel_x(ram), 65.9, places=1)

    def test_dodge_detector_rewards_dodge_after_move(self) -> None:
        detector = DodgeDetector(bonus=0.25, column_radius=8.0, required_aligned=2)
        ale = FakeALE()

        # A bullet close to the player (bottom 183, imminent) in the player's
        # column; the player dodges out of the column on the third step.
        with patch("scripts.danger._detect", return_value=([], [])):
            with patch.object(
                detector, "_enemy_bullets", return_value=[(50, 175, 183)]
            ):
                r1 = detector.step(ale, 50.0)  # bullet enters player's column
                r2 = detector.step(ale, 50.0)  # still aligned (threat grows)
                r3 = detector.step(ale, 70.0)  # player dodges out of the column
        self.assertAlmostEqual(r1, 0.0)
        self.assertAlmostEqual(r2, 0.0)
        self.assertAlmostEqual(r3, 0.25)

    def test_dodge_detector_no_reward_if_bullet_vanishes(self) -> None:
        detector = DodgeDetector(bonus=0.25, column_radius=8.0, required_aligned=1)
        ale = FakeALE()

        # Bullet is present for two steps, then disappears (missed/passed), while
        # the player does not move: no dodge should fire.
        with patch("scripts.danger._detect", return_value=([], [])):
            with patch.object(
                detector, "_enemy_bullets", side_effect=[[(50, 175, 183)], []]
            ):
                r1 = detector.step(ale, 50.0)
                r2 = detector.step(ale, 50.0)
        self.assertAlmostEqual(r1, 0.0)
        self.assertAlmostEqual(r2, 0.0)

    def test_dodge_detector_ttc_gating_blocks_far_bullet(self) -> None:
        detector = DodgeDetector(bonus=0.25, column_radius=8.0, required_aligned=1)
        ale = FakeALE()

        # A bullet far above the player (bottom 100, not imminent): even though
        # the player moves out of its column, no dodge fires.
        with patch("scripts.danger._detect", return_value=([], [])):
            with patch.object(
                detector, "_enemy_bullets", return_value=[(50, 92, 100)]
            ):
                r1 = detector.step(ale, 50.0)
                r2 = detector.step(ale, 70.0)  # player moves out of column
        self.assertAlmostEqual(r1, 0.0)
        self.assertAlmostEqual(r2, 0.0)


if __name__ == "__main__":
    unittest.main()
