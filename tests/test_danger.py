from __future__ import annotations

import unittest

import numpy as np

from scripts.danger import DodgeDetector, player_pixel_x
from scripts.environment import make_env


_ENEMY = (142, 142, 142)
_BUNKER = (181, 83, 40)
_SHIP = (50, 132, 50)


class FakeALE:
    def __init__(self) -> None:
        self.frame = np.zeros((210, 160, 3), dtype=np.uint8)
        self.lives_remaining = 3

    def getScreenRGB(self, buffer: np.ndarray) -> None:
        buffer[:] = self.frame

    def lives(self) -> int:
        return self.lives_remaining


class DangerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ale = FakeALE()
        self.detector = DodgeDetector(bonus=0.25)

    def step(self, player_x, *bullets, bunker=(), color=_ENEMY):
        self.ale.frame.fill(0)
        for x, y in bunker:
            self.ale.frame[y, x] = _BUNKER
        for x, bottom in bullets:
            self.ale.frame[bottom - 7:bottom + 1, x] = color
        return self.detector.step(self.ale, player_x)

    def test_player_pixel_x_matches_real_ale_ship_when_moving_both_ways(self):
        env = make_env(42, render_mode="rgb_array")
        try:
            env.reset(seed=42)
            centers = []
            for action, count in ((1, 60), (2, 18), (3, 18)):
                for _ in range(count):
                    env.step(action)
                _, xs = np.where(np.all(env.render()[182:195] == _SHIP, axis=-1))
                self.assertGreaterEqual(len(xs), 30)
                center = float(xs.mean())
                centers.append(center)
                self.assertLessEqual(
                    abs(player_pixel_x(env.unwrapped.ale.getRAM()) - center), 1.0
                )
            self.assertGreater(centers[1], centers[0] + 20)
            self.assertLess(centers[2], centers[1] - 5)
        finally:
            env.close()

    def test_descending_projectile_is_rewarded_only_once(self):
        self.assertEqual(self.step(50, (50, 161)), 0.0)
        self.assertEqual(self.step(50, (50, 165)), 0.0)
        self.assertEqual(self.step(70, (50, 169)), 0.25)
        self.assertEqual(self.step(50, (50, 173)), 0.0)
        self.assertEqual(self.step(70, (50, 177)), 0.0)

    def test_ttc_uses_speed_at_the_same_distance(self):
        for speed, expected in ((2, 0.0), (5, 0.25)):
            with self.subTest(speed=speed):
                self.detector.reset()
                self.step(50, (50, 161 - speed))
                self.step(50, (50, 161))
                self.assertEqual(self.step(70, (50, 161 + speed)), expected)

    def test_requires_the_configured_number_of_aligned_samples(self):
        self.detector = DodgeDetector(bonus=0.25, required_aligned=2)
        self.step(50, (50, 161))
        self.step(50, (50, 165))
        self.assertEqual(self.step(70, (50, 169)), 0.0)
        self.step(50, (50, 173))
        self.step(50, (50, 177))
        self.assertEqual(self.step(70, (50, 181)), 0.25)

    def test_disappearing_bullet_does_not_reward_even_if_player_moves(self):
        self.step(50, (50, 161))
        self.step(50, (50, 165))
        self.assertEqual(self.step(70), 0.0)
        self.assertEqual(self.step(70, (50, 173)), 0.0)

    def test_bunker_pixels_block_reward_in_either_frame(self):
        bunker = ((45, 172),)
        for before, after in ((bunker, ()), ((), bunker), (bunker, bunker)):
            with self.subTest(before=before, after=after):
                self.detector.reset()
                self.step(45, (45, 161))
                self.step(45, (45, 165), bunker=before)
                self.assertEqual(self.step(70, (45, 169), bunker=after), 0.0)

    def test_gap_in_bunker_does_not_block_projectile(self):
        bunker = ((44, 172), (46, 172))
        self.step(45, (45, 161), bunker=bunker)
        self.step(45, (45, 165), bunker=bunker)
        self.assertEqual(self.step(70, (45, 169), bunker=bunker), 0.25)

    def test_ascending_or_non_enemy_projectiles_do_not_earn_reward(self):
        self.step(50, (50, 180))
        self.step(50, (50, 176))
        self.assertEqual(self.step(70, (50, 172)), 0.0)
        self.detector.reset()
        self.step(50, (50, 161), color=_SHIP)
        self.step(50, (50, 165), color=_SHIP)
        self.assertEqual(self.step(70, (50, 169), color=_SHIP), 0.0)

    def test_unmatched_or_ambiguous_projectiles_do_not_continue_threat(self):
        for current in (((53, 169),), ((49, 169), (51, 169)), ((50, 182),)):
            with self.subTest(current=current):
                self.detector.reset()
                self.step(50, (50, 161))
                self.step(50, (50, 165))
                self.assertEqual(self.step(70, *current), 0.0)

    def test_projectile_at_impact_row_does_not_earn_reward(self):
        self.step(50, (50, 177))
        self.step(50, (50, 181))
        self.assertEqual(self.step(70, (50, 185)), 0.0)

    def test_life_loss_or_reset_clears_pending_threat(self):
        for lose_life in (True, False):
            with self.subTest(lose_life=lose_life):
                self.detector.reset()
                self.step(50, (50, 161))
                self.step(50, (50, 165))
                if lose_life:
                    self.ale.lives_remaining -= 1
                else:
                    self.detector.reset()
                self.assertEqual(self.step(70, (50, 169)), 0.0)


if __name__ == "__main__":
    unittest.main()
