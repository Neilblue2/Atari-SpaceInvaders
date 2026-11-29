from __future__ import annotations

import numpy as np
import torch

from .environment import make_env
from .learning import choose_action
from .metrics import EvaluationResult, WaveTracker
from .model import QNetwork


def evaluate(
    network: QNetwork | None,
    device: torch.device,
    seed: int,
    episodes: int,
    max_pool: bool = True,
    epsilon: float = 0.05,
) -> list[EvaluationResult]:
    env = make_env(seed, render_mode="rgb_array", max_pool=max_pool)
    rng = np.random.default_rng(seed)
    results: list[EvaluationResult] = []
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            wave_tracker = WaveTracker()
            wave_tracker.reset(env.render(), env.unwrapped.ale.lives())
            total_reward = 0.0
            length = 0
            done = False
            previous_lives = env.unwrapped.ale.lives()
            lives_lost = 0
            action_counts = [0] * env.action_space.n
            while not done:
                if network is None or rng.random() < epsilon:
                    action = int(rng.integers(env.action_space.n))
                else:
                    action = choose_action(network, np.asarray(observation), env.action_space.n, 0.0, device)
                action_counts[action] += 1
                observation, reward, terminated, truncated, _ = env.step(action)
                lives = env.unwrapped.ale.lives()
                lives_lost += max(0, previous_lives - lives)
                previous_lives = lives
                total_reward += float(reward)
                length += 1
                done = terminated or truncated
                wave_tracker.update(
                    env.render(),
                    env.unwrapped.ale.lives(),
                    done=done,
                )
            results.append(
                EvaluationResult(
                    total_reward,
                    length,
                    wave_tracker.wave,
                    lives_lost,
                    tuple(action_counts),
                    previous_lives,
                )
            )
    finally:
        env.close()
    return results
