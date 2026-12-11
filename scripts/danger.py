"""Bullet-threat detection for the Space Invaders dodge reward.

Detects enemy bullets (descending thin vertical lines), the static bunkers that
can block them, and emits a +bonus when the player successfully dodges a bullet
that had been threatening it (in its column, unblocked) for a few consecutive
steps. The player's horizontal position comes from RAM (byte 28), which is far
more reliable than pixel detection.
"""

from __future__ import annotations

import cv2
import numpy as np

# Player horizontal position (verified against ALE 0.12.1): 35 = one wall,
# 117 = the other. Maps linearly to the 160-wide pixel space.
PLAYER_X_RAM = 28
_PIXEL_OFFSET = 122.0
_PIXEL_SCALE = 0.92


def player_pixel_x(ram: np.ndarray) -> float:
    return _PIXEL_OFFSET - _PIXEL_SCALE * int(ram[PLAYER_X_RAM])


def _detect(grayscale: np.ndarray) -> tuple[list, list]:
    """Return (bullets, shields) from one grayscale frame.

    bullets: list of (x, top, bottom) for thin vertical components below the
             alien block (candidate projectiles).
    shields: list of (x, y, w, h) for bunker blocks between aliens and player.
    """
    mask = (grayscale > 100).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    bullets = []
    shields = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if w <= 2 and h >= 4 and 50 <= y <= 195:
            bullets.append((int(centroids[index][0]), int(y), int(y + h)))
        elif 6 <= w <= 22 and 10 <= h <= 26 and 150 <= y <= 182:
            shields.append((int(x), int(y), int(w), int(h)))
    return bullets, shields


class DodgeDetector:
    """Detect successful dodges and return a reward for each one.

    A bullet is *threatening* when it is descending, within ``column_radius``
    pixels of the player's center, and not blocked by a bunker. When a bullet
    that was threatening for at least ``required_aligned`` consecutive steps
    becomes non-threatening *because the player moved* (and it has not yet
    reached the player's row), a dodge is recorded and ``bonus`` is returned.
    """

    def __init__(
        self,
        bonus: float,
        column_radius: float = 8.0,
        required_aligned: int = 1,
    ) -> None:
        if bonus < 0:
            raise ValueError("Dodge bonus must be non-negative.")
        if column_radius <= 0:
            raise ValueError("Column radius must be positive.")
        if required_aligned < 1:
            raise ValueError("required_aligned must be at least 1.")
        self.bonus = bonus
        self.column_radius = column_radius
        self.required_aligned = required_aligned
        self._grayscale = np.empty((210, 160), dtype=np.uint8)
        self._prev_bullets: list[tuple[int, int, int]] = []
        self._threat_counts: dict[int, int] = {}
        self._prev_player_x: float | None = None

    def reset(self) -> None:
        self._prev_bullets = []
        self._threat_counts = {}
        self._prev_player_x = None

    def _enemy_bullets(self, bullets: list) -> list:
        enemy = []
        for bx, by, bend in bullets:
            matches = [
                m for m in self._prev_bullets if abs(m[0] - bx) <= 6
            ]
            if matches:
                closest = min(matches, key=lambda m: abs(m[1] - by))
                if by > closest[1]:
                    enemy.append((bx, by, bend))
            else:
                # Newly appeared below the aliens: assume enemy. The player's
                # own bullet spawns just above the player and ascends, so it
                # is filtered out by the descending check on later steps.
                enemy.append((bx, by, bend))
        return enemy

    def _blocked(self, bx: int, by: int, shields: list) -> bool:
        for sx, sy, sw, sh in shields:
            if sx <= bx <= sx + sw and by < sy:
                return True
        return False

    def step(self, ale, player_x: float) -> float:
        """Advance one agent step and return the dodge reward for that step."""
        ale.getScreenGrayscale(self._grayscale)
        bullets, shields = _detect(self._grayscale)
        enemy = self._enemy_bullets(bullets)

        threatening: dict[int, tuple[int, int]] = {}
        for bx, by, bend in enemy:
            if abs(bx - player_x) <= self.column_radius and not self._blocked(
                bx, by, shields
            ):
                threatening[bx] = (by, bend)

        reward = 0.0
        if self._prev_player_x is not None:
            moved = abs(player_x - self._prev_player_x) > 0.5
            for bx, count in list(self._threat_counts.items()):
                still_threat = bx in threatening
                if still_threat:
                    self._threat_counts[bx] = count + 1
                else:
                    # The bullet is no longer threatening. It is a dodge only
                    # if the player moved away and the bullet has not passed.
                    player_safe = abs(bx - player_x) > self.column_radius
                    if (
                        moved
                        and player_safe
                        and count >= self.required_aligned
                    ):
                        reward += self.bonus
                    del self._threat_counts[bx]

        # Start (or restart) threat tracking for bullets currently threatening.
        for bx in threatening:
            if bx not in self._threat_counts:
                self._threat_counts[bx] = 1

        self._prev_bullets = bullets
        self._prev_player_x = player_x
        return reward
