"""Frozen random Atari states and Monte Carlo Q-value diagnostics."""
from collections import deque
import numpy as np
import torch

from .environment import make_env


class HeldOutStates:
    def __init__(self, count: int, seed: int, max_pool: bool):
        self.env = make_env(seed, max_pool=max_pool)
        self.rng = np.random.default_rng(seed)
        self.states = []
        observation, _ = self.env.reset(seed=seed)
        while len(self.states) < count:
            action = int(self.rng.integers(self.env.action_space.n))
            self.states.append((self.env.unwrapped.ale.cloneSystemState(),
                                np.asarray(observation).copy(), action))
            observation, _, terminated, truncated, _ = self.env.step(action)
            if terminated or truncated:
                observation, _ = self.env.reset()

    def measure(self, network, device, seed: int, horizon: int = 1000):
        rng = np.random.default_rng(seed)
        biases = []
        for ale_state, stack, initial_action in self.states:
            self.env.reset(seed=seed)
            self.env.unwrapped.ale.restoreSystemState(ale_state)
            self.env.obs_queue = deque((frame.copy() for frame in stack), maxlen=4)
            observation = stack.copy()
            with torch.no_grad():
                tensor = torch.as_tensor(observation, device=device).unsqueeze(0).float() / 255
                prediction = float(network(tensor)[0, initial_action].item())
            initial_lives = self.env.unwrapped.ale.lives()
            discount = 1.0
            reference = 0.0
            action = initial_action
            for step in range(horizon):
                observation, reward, terminated, truncated, _ = self.env.step(action)
                reference += discount * float(np.sign(reward))
                discount *= 0.99
                if terminated or truncated or self.env.unwrapped.ale.lives() < initial_lives:
                    break
                if rng.random() < 0.05:
                    action = int(rng.integers(self.env.action_space.n))
                else:
                    with torch.no_grad():
                        tensor = torch.as_tensor(observation, device=device).unsqueeze(0).float() / 255
                        action = int(network(tensor).argmax(dim=1).item())
            else:
                with torch.no_grad():
                    tensor = torch.as_tensor(observation, device=device).unsqueeze(0).float() / 255
                    values = network(tensor)[0]
                    reference += discount * float((0.95 * values.max() + 0.05 * values.mean()).item())
            biases.append(prediction - reference)
        return float(np.mean(biases))

    def close(self):
        self.env.close()
