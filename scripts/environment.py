from __future__ import annotations

from typing import Callable
from functools import partial

import ale_py
import gymnasium as gym
import numpy as np
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation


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


def make_env(
    seed: int,
    render_mode: str | None = None,
    raw_frame_callback: Callable[[np.ndarray], None] | None = None,
    training: bool = False,
    max_pool: bool = True,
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
    env = AtariPreprocessing(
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
    env = FrameStackObservation(env, stack_size=4)
    env.action_space.seed(seed)
    return env


def make_env_thunk(
    seed: int,
    max_pool: bool = True,
    training: bool = True,
) -> Callable[[], gym.Env]:
    return partial(make_env, seed=seed, training=training, max_pool=max_pool)
