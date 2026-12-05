from __future__ import annotations

import torch
from torch import nn


OBSERVATION_SHAPE = (4, 84, 84)


class QNetwork(nn.Module):
    def __init__(self, action_count: int, dueling: bool = False) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.dueling = dueling
        if dueling:
            # Shared FC trunk followed by separate value / advantage heads,
            # matching the documented architecture. Zero-initialising the
            # advantage output keeps Q = V at the start of training and is the
            # standard stabiliser for dueling DQN.
            self.trunk = nn.Sequential(
                nn.Linear(64 * 7 * 7, 512),
                nn.ReLU(),
            )
            self.value = nn.Linear(512, 1)
            self.advantage = nn.Linear(512, action_count)
            nn.init.zeros_(self.advantage.weight)
            nn.init.zeros_(self.advantage.bias)
        else:
            # Keep the single-stream parameter layout unchanged so existing
            # DQN / Double-DQN checkpoints load without remapping.
            self.value = nn.Sequential(
                nn.Linear(64 * 7 * 7, 512),
                nn.ReLU(),
                nn.Linear(512, action_count),
            )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        features = self.features(observations)
        if self.dueling:
            hidden = self.trunk(features)
            value = self.value(hidden)
            advantage = self.advantage(hidden)
            return value + advantage - advantage.mean(dim=1, keepdim=True)
        return self.value(features)
