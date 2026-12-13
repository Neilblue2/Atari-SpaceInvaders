"""Track descending enemy projectiles and reward verified dodges in Space Invaders."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np


PLAYER_X_RAM = 28
PLAYER_ROW = 185
_PROJECTILE_TOP = 50
_ENEMY_COLOR = (142, 142, 142)
_BUNKER_COLOR = (181, 83, 40)
_MAX_DESCENT = 12  # Pixels per agent step, with four ALE frames per step.


def player_pixel_x(ram: np.ndarray) -> float:
    # In ALE 0.12.1 the visible ship center is RAM[28] + 1 to +3 pixels.
    return float(int(ram[PLAYER_X_RAM]) + 2)


@dataclass(frozen=True)
class _Bullet:
    left: int
    right: int
    top: int
    bottom: int

    @property
    def x(self) -> float:
        return (self.left + self.right) / 2

    def follows(self, previous: _Bullet) -> bool:
        return (
            abs(self.x - previous.x) <= 1
            and 0 < self.top - previous.top <= _MAX_DESCENT
            and 0 < self.bottom - previous.bottom <= _MAX_DESCENT
        )


@dataclass(frozen=True)
class _Track:
    bullet: _Bullet
    aligned_steps: int = 0
    rewarded: bool = False


def _detect_bullets(rgb: np.ndarray) -> list[_Bullet]:
    mask = cv2.inRange(rgb[_PROJECTILE_TOP:], _ENEMY_COLOR, _ENEMY_COLOR)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [
        _Bullet(x, x + width - 1, y + _PROJECTILE_TOP,
                y + _PROJECTILE_TOP + height - 1)
        for x, y, width, height, _ in stats[1:].tolist()
        if width <= 2 and 4 <= height <= 12
    ]


class DodgeDetector:
    """Reward moving out of a confirmed, unblocked projectile's path once.

    A projectile must be matched uniquely between successive frames. TTC is
    measured in agent steps using its observed downward displacement.
    """

    def __init__(
        self,
        bonus: float,
        column_radius: float = 8.0,
        required_aligned: int = 1,
        ttc_threshold: float = 6.0,
    ) -> None:
        if bonus < 0:
            raise ValueError("Dodge bonus must be non-negative.")
        if column_radius <= 0:
            raise ValueError("Column radius must be positive.")
        if required_aligned < 1:
            raise ValueError("required_aligned must be at least 1.")
        if ttc_threshold <= 0:
            raise ValueError("TTC threshold in agent steps must be positive.")
        self.bonus = bonus
        self.column_radius = column_radius
        self.required_aligned = required_aligned
        self.ttc_threshold = ttc_threshold
        self._rgb = np.empty((210, 160, 3), dtype=np.uint8)
        self.reset()

    def reset(self) -> None:
        self._tracks: list[_Track] = []
        self._prev_player_x: float | None = None
        self._lives: int | None = None

    def step(self, ale, player_x: float) -> float:
        """Advance one agent step and return the total verified dodge bonus."""
        lives = ale.lives()
        if self._lives is not None and lives != self._lives:
            self.reset()
        self._lives = lives

        ale.getScreenRGB(self._rgb)
        bullets = _detect_bullets(self._rgb)
        bunkers = cv2.inRange(self._rgb[:PLAYER_ROW], _BUNKER_COLOR, _BUNKER_COLOR)
        candidates = [
            [index for index, track in enumerate(self._tracks)
             if bullet.follows(track.bullet)]
            for bullet in bullets
        ]
        match_counts = Counter(index for matches in candidates for index in matches)

        tracks = []
        reward = 0.0
        for bullet, matches in zip(bullets, candidates):
            if len(matches) != 1 or match_counts[matches[0]] != 1:
                tracks.append(_Track(bullet))
                continue

            previous = self._tracks[matches[0]]
            speed = bullet.bottom - previous.bullet.bottom
            ttc = (PLAYER_ROW - bullet.bottom) / speed
            blocked = bunkers[bullet.bottom + 1:, bullet.left:bullet.right + 1].any()
            imminent = 0 < ttc <= self.ttc_threshold and not blocked
            aligned = abs(bullet.x - player_x) <= self.column_radius
            aligned_steps = previous.aligned_steps + 1 if imminent and aligned else 0
            rewarded = previous.rewarded
            if (
                imminent
                and not rewarded
                and previous.aligned_steps >= self.required_aligned
                and self._prev_player_x is not None
                and abs(bullet.x - self._prev_player_x) <= self.column_radius
                and not aligned
            ):
                reward += self.bonus
                rewarded = True
            tracks.append(_Track(bullet, aligned_steps, rewarded))

        self._tracks = tracks
        self._prev_player_x = player_x
        return reward
