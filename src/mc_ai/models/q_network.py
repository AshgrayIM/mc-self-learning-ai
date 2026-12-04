"""Dueling Q-Network built on top of the IMPALA Residual VisualEncoder."""

from __future__ import annotations

import torch
import torch.nn as nn

from mc_ai.models.encoder import VisualEncoder


class DuelingQNetwork(nn.Module):
    """Dueling Double DQN architecture: Q(s, a) = V(s) + (A(s, a) - mean_a A(s, a))."""

    def __init__(
        self,
        num_actions: int,
        in_channels: int = 12,
        feature_dim: int = 512,
        hidden_dim: int = 512,
    ):
        super().__init__()
        self.num_actions = num_actions
        self.encoder = VisualEncoder(in_channels=in_channels, feature_dim=feature_dim)

        self.value_stream = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ELU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ELU(inplace=True),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.encoder(obs)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        return value + (advantage - advantage.mean(dim=-1, keepdim=True))
