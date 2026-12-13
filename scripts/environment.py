from __future__ import annotations

from typing import Callable
from functools import partial

import ale_py
import gymnasium as gym
import numpy as np
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

from .danger import DodgeDetector, player_pixel_x


class RawFrameCapture(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        callback: Callable[[np.ndarray], None],
    ) -> None:
        super().__init__(env)
        self.callback = callback

    def step(self, action: int):
        result = self.env.step(action)
        frame = self.env.render()
        if frame is None:
            raise RuntimeError("The Atari environment did not return an RGB frame.")
        self.callback(np.asarray(frame).copy())
        return result


class _SpaceInvadersPreprocessing(AtariPreprocessing):
    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        if truncated and not terminated:
            # Gymnasium can exit the frame-skip loop before refreshing the
            # pooling buffers. Use the actual final screen for bootstrapping.
            self.ale.getScreenGrayscale(self.obs_buffer[0])
            self.obs_buffer[1][:] = self.obs_buffer[0]
            observation = self._get_obs()
        return observation, reward, terminated, truncated, info


class EpisodicLife(gym.Wrapper):
    """End a training episode on life loss while continuing the same game."""
    def __init__(self, env):
        super().__init__(env)
        self.lives = 0
        self.real_done = True

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.real_done = terminated or truncated
        lives = self.unwrapped.ale.lives()
        life_lost = 0 < lives < self.lives
        self.lives = lives
        return observation, reward, terminated or life_lost, truncated, info

    def reset(self, **kwargs):
        if self.real_done or kwargs.get("seed") is not None:
            observation, info = self.env.reset(**kwargs)
        else:
            observation, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                observation, info = self.env.reset(**kwargs)
        self.lives = self.unwrapped.ale.lives()
        return observation, info


# Space Invaders stores the number of invaders left in the current wave here.
# Verified against ALE 0.12.1: starts at 36 and decrements by one per kill.
INVADERS_LEFT_RAM = 17


class InvadersProgressPotential:
    """Potential-based shaping on cumulative invader kills.

    ``phi = weight * (wave_size * wave - invaders_left)`` is continuous across
    wave transitions: when a wave clears, the wave counter advances and the
    invader count is restored, so the potential does not jump.  ``step`` returns
    the potential-based shaping term ``gamma * phi' - phi``.
    """

    def __init__(self, weight: float, gamma: float) -> None:
        if weight < 0:
            raise ValueError("Shaping weight must be non-negative.")
        if not 0 < gamma <= 1:
            raise ValueError("Shaping gamma must be in (0, 1].")
        self.weight = weight
        self.gamma = gamma
        self.wave = 1
        self.wave_size = 0
        self.prev_invaders_left = 0
        self.phi = 0.0

    def reset(self, invaders_left: int) -> None:
        self.wave = 1
        self.wave_size = invaders_left
        self.prev_invaders_left = invaders_left
        self.phi = 0.0

    def step(self, invaders_left: int) -> float:
        if invaders_left > self.prev_invaders_left:
            # A new wave (or a new game) restored the invader count.
            self.wave += 1
            self.wave_size = invaders_left
        self.prev_invaders_left = invaders_left
        phi = self.weight * (self.wave_size * self.wave - invaders_left)
        shaping = self.gamma * phi - self.phi
        self.phi = phi
        return shaping


class WaveClearPotential:
    """Potential-based shaping on the number of waves cleared.

    ``phi = weight * (wave - 1)`` only advances when a wave is cleared (the
    invader count is restored), so ``step`` emits a single ``~weight`` bonus at
    that moment and a tiny ``-(1 - gamma) * phi`` drift otherwise.  Unlike the
    per-kill ``InvadersProgressPotential``, this provides no reward for
    individual kills; it only rewards surviving to clear a wave.
    """

    def __init__(self, weight: float, gamma: float) -> None:
        if weight < 0:
            raise ValueError("Shaping weight must be non-negative.")
        if not 0 < gamma <= 1:
            raise ValueError("Shaping gamma must be in (0, 1].")
        self.weight = weight
        self.gamma = gamma
        self.wave = 1
        self.prev_invaders_left = 0
        self.phi = 0.0

    def reset(self, invaders_left: int) -> None:
        self.wave = 1
        self.prev_invaders_left = invaders_left
        self.phi = 0.0

    def step(self, invaders_left: int, *, terminated: bool = False) -> float:
        if terminated:
            shaping = -self.phi
            self.phi = 0.0
            return shaping
        if invaders_left > self.prev_invaders_left:
            # A wave was cleared (or a new game started): invaders restored.
            self.wave += 1
        self.prev_invaders_left = invaders_left
        phi = self.weight * (self.wave - 1)
        shaping = self.gamma * phi - self.phi
        self.phi = phi
        return shaping


class RewardTransform(gym.Wrapper):
    """Training-only reward transform plus optional potential-based shaping.

    The returned reward is the reward used for learning; the untouched ALE
    reward is kept in ``info["raw_reward"]`` so episode returns stay comparable
    with evaluation (which never uses this wrapper).
    """

    def __init__(
        self,
        env: gym.Env,
        reward_mode: str = "sign",
        reward_scale: float = 10.0,
        reward_clip: float | None = None,
        shaping: str = "none",
        shaping_weight: float = 0.5,
        survival_bonus: float = 0.0,
        death_penalty: float = 0.0,
        dodge_bonus: float = 0.0,
        gamma: float = 0.99,
    ) -> None:
        super().__init__(env)
        if reward_mode not in ("sign", "magnitude"):
            raise ValueError(f"Unknown reward mode: {reward_mode!r}.")
        if shaping not in ("none", "invaders", "wave"):
            raise ValueError(f"Unknown shaping mode: {shaping!r}.")
        if reward_mode == "magnitude" and reward_scale <= 0:
            raise ValueError("Reward scale must be positive.")
        if reward_clip is not None and reward_clip <= 0:
            raise ValueError("Reward clip must be positive when set.")
        if survival_bonus < 0:
            raise ValueError("Survival bonus must be non-negative.")
        if death_penalty < 0:
            raise ValueError("Death penalty must be non-negative.")
        if dodge_bonus < 0:
            raise ValueError("Dodge bonus must be non-negative.")
        self.reward_mode = reward_mode
        self.reward_scale = reward_scale
        self.reward_clip = reward_clip
        self.survival_bonus = survival_bonus
        self.death_penalty = death_penalty
        self.prev_lives = None
        self.dodge_detector = (
            DodgeDetector(dodge_bonus) if dodge_bonus > 0 else None
        )
        if shaping == "invaders":
            self.potential = InvadersProgressPotential(shaping_weight, gamma)
        elif shaping == "wave":
            self.potential = WaveClearPotential(shaping_weight, gamma)
        else:
            self.potential = None

    def _invaders_left(self) -> int:
        value = int(self.unwrapped.ale.getRAM()[INVADERS_LEFT_RAM])
        if not 0 <= value <= 64:
            raise RuntimeError(
                f"Unexpected invaders-left value {value} from RAM byte "
                f"{INVADERS_LEFT_RAM}; the ROM layout may have changed."
            )
        return value

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        if self.potential is not None:
            self.potential.reset(self._invaders_left())
        self.prev_lives = self.unwrapped.ale.lives()
        if self.dodge_detector is not None:
            self.dodge_detector.reset()
        info["raw_reward"] = 0.0
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        raw_reward = float(reward)
        transformed_reward = (
            min(raw_reward, self.reward_clip)
            if self.reward_clip is not None
            else raw_reward
        )
        if self.reward_mode == "magnitude":
            train_reward = transformed_reward / self.reward_scale
        else:
            train_reward = float(np.sign(transformed_reward))
        if isinstance(self.potential, WaveClearPotential):
            train_reward += self.potential.step(self._invaders_left(), terminated=terminated)
        elif self.potential is not None:
            train_reward += self.potential.step(self._invaders_left())
        if self.survival_bonus and not (terminated or truncated):
            train_reward += self.survival_bonus
        if self.death_penalty:
            lives = self.unwrapped.ale.lives()
            if self.prev_lives is not None and lives < self.prev_lives:
                train_reward -= self.death_penalty
            self.prev_lives = lives
        if self.dodge_detector is not None:
            player_x = player_pixel_x(self.unwrapped.ale.getRAM())
            train_reward += self.dodge_detector.step(self.unwrapped.ale, player_x)
        info["raw_reward"] = raw_reward
        return observation, train_reward, terminated, truncated, info


def make_env(
    seed: int,
    render_mode: str | None = None,
    raw_frame_callback: Callable[[np.ndarray], None] | None = None,
    training: bool = False,
    max_pool: bool = True,
    reward_mode: str | None = None,
    reward_scale: float = 10.0,
    reward_clip: float | None = None,
    shaping: str = "none",
    shaping_weight: float = 0.5,
    survival_bonus: float = 0.0,
    death_penalty: float = 0.0,
    dodge_bonus: float = 0.0,
    gamma: float = 0.99,
) -> gym.Env:
    gym.register_envs(ale_py)
    env = gym.make(
        "ALE/SpaceInvaders-v5",
        frameskip=1,
        repeat_action_probability=0.0,
        render_mode=render_mode,
    )
    if raw_frame_callback is not None:
        if render_mode != "rgb_array":
            raise ValueError("Raw frame capture requires render_mode='rgb_array'.")
        env = RawFrameCapture(env, raw_frame_callback)
    env = _SpaceInvadersPreprocessing(
        env,
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        grayscale_obs=True,
        scale_obs=False,
    )
    if not max_pool:
        preprocessing = env
        original_get_obs = preprocessing._get_obs
        def last_frame_obs():
            preprocessing.ale.getScreenGrayscale(preprocessing.obs_buffer[0])
            preprocessing.obs_buffer[1][:] = preprocessing.obs_buffer[0]
            return original_get_obs()
        preprocessing._get_obs = last_frame_obs
    if training:
        env = EpisodicLife(env)
    if (
        reward_mode is not None
        or shaping != "none"
        or survival_bonus > 0
        or death_penalty > 0
        or dodge_bonus > 0
    ):
        env = RewardTransform(
            env,
            reward_mode=reward_mode or "sign",
            reward_scale=reward_scale,
            reward_clip=reward_clip,
            shaping=shaping,
            shaping_weight=shaping_weight,
            survival_bonus=survival_bonus,
            death_penalty=death_penalty,
            dodge_bonus=dodge_bonus,
            gamma=gamma,
        )
    env = FrameStackObservation(env, stack_size=4)
    env.action_space.seed(seed)
    return env


def make_env_thunk(
    seed: int,
    max_pool: bool = True,
    training: bool = True,
    reward_mode: str | None = None,
    reward_scale: float = 10.0,
    reward_clip: float | None = None,
    shaping: str = "none",
    shaping_weight: float = 0.5,
    survival_bonus: float = 0.0,
    death_penalty: float = 0.0,
    dodge_bonus: float = 0.0,
    gamma: float = 0.99,
) -> Callable[[], gym.Env]:
    return partial(
        make_env,
        seed=seed,
        training=training,
        max_pool=max_pool,
        reward_mode=reward_mode,
        reward_scale=reward_scale,
        reward_clip=reward_clip,
        shaping=shaping,
        shaping_weight=shaping_weight,
        survival_bonus=survival_bonus,
        death_penalty=death_penalty,
        dodge_bonus=dodge_bonus,
        gamma=gamma,
    )
