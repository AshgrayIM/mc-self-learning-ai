"""Lightweight CNN visual encoder for 64x64 RGB Minecraft frames."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def preprocess_obs(obs: np.ndarray | torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
    """Convert HWC uint8 (64, 64, 3) or batched (B, 64, 64, 3) frames to float32 NCHW in [0, 1]."""
    if isinstance(obs, np.ndarray):
        tensor = torch.from_numpy(obs)
    else:
        tensor = obs

    if tensor.ndim == 3:
        # (H, W, C) -> (1, C, H, W)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    elif tensor.ndim == 4 and tensor.shape[-1] == 3:
        # (B, H, W, C) -> (B, C, H, W)
        tensor = tensor.permute(0, 3, 1, 2)
    elif tensor.ndim != 4:
        raise ValueError(f"Expected 3D or 4D image tensor, got shape {tuple(tensor.shape)}")

    if device is not None:
        tensor = tensor.to(device=device, non_blocking=True)
    if tensor.dtype == torch.uint8:
        tensor = tensor.float().div_(255.0)
    else:
        tensor = tensor.float()
    return tensor.contiguous()


class VisualEncoder(nn.Module):
    """Compact 4-layer CNN compressing 64x64x3 RGB frames into a normalized feature vector."""

    def __init__(self, in_channels: int = 3, feature_dim: int = 256):
        super().__init__()
        self.in_channels = in_channels
        self.feature_dim = feature_dim

        # 64x64 -> 32x32 -> 16x16 -> 8x8 -> 4x4
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.ELU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.ELU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.ELU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.ELU(inplace=True),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 4 * 4, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ELU(inplace=True),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(module.weight, gain=nn.init.calculate_gain("relu"))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4 and x.shape[-1] == self.in_channels and x.shape[1] != self.in_channels:
            x = x.permute(0, 3, 1, 2)
        if x.dtype == torch.uint8:
            x = x.float().div(255.0)
        return self.fc(self.conv(x))
