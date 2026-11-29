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
        self.value = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, 1 if dueling else action_count),
        )
        if dueling:
            self.advantage = nn.Sequential(
                nn.Linear(64 * 7 * 7, 512), nn.ReLU(), nn.Linear(512, action_count)
            )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        features = self.features(observations)
        value = self.value(features)
        if self.dueling:
            advantage = self.advantage(features)
            return value + advantage - advantage.mean(dim=1, keepdim=True)
        return value
