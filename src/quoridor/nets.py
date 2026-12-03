from __future__ import annotations

import gymnasium as gym
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class _ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.conv2(torch.relu(self.conv1(x))))


class QuoridorCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, channels: int = 32, blocks: int = 2,
                 features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        c_in, h, w = observation_space.shape
        self.body = nn.Sequential(
            nn.Conv2d(c_in, channels, 3, padding=1),
            nn.ReLU(),
            *[_ResBlock(channels) for _ in range(blocks)],
            nn.Flatten(),
            nn.Linear(channels * h * w, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.body(observations)
