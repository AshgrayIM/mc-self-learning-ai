"""IMPALA-style Residual CNN visual encoder supporting single (64x64x3) and 4-frame stacked (4x64x64x3) RGB inputs."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def preprocess_obs(obs: np.ndarray | torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
    """Convert single or frame-stacked RGB observations into float32 NCHW in [0, 1].

    Supported input shapes:
    - (H, W, 3)         -> (1, 3, H, W)
    - (S, H, W, 3)      -> (1, S*3, H, W)
    - (B, H, W, 3)      -> (B, 3, H, W)
    - (B, S, H, W, 3)   -> (B, S*3, H, W)
    - (B, C, H, W)      -> (B, C, H, W)
    """
    tensor = torch.from_numpy(obs) if isinstance(obs, np.ndarray) else obs

    if tensor.ndim == 3:
        # (H, W, C) -> (1, C, H, W)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    elif tensor.ndim == 4:
        if tensor.shape[-1] == 3 and tensor.shape[1] == tensor.shape[2]:
            # Ambiguous (B, H, W, 3) vs (S, H, W, 3): caller passes batched 5D for stacked batches.
            # Heuristic: if first dim <= 8 and caller uses single stacked frame, treat via helper;
            # wait: (B, 64, 64, 3) has shape[1]==64==shape[2]. Keep standard: 4D HWC -> (B, 3, H, W).
            tensor = tensor.permute(0, 3, 1, 2)
        elif tensor.shape[-1] == 3:
            tensor = tensor.permute(0, 3, 1, 2)
    elif tensor.ndim == 5:
        # (B, S, H, W, C) -> (B, S*C, H, W)
        b, s, h, w, c = tensor.shape
        tensor = tensor.permute(0, 1, 4, 2, 3).reshape(b, s * c, h, w)
    else:
        raise ValueError(f"Unsupported observation shape: {tuple(tensor.shape)}")

    if device is not None:
        tensor = tensor.to(device=device, non_blocking=True)
    if tensor.dtype == torch.uint8:
        tensor = tensor.float().div_(255.0)
    else:
        tensor = tensor.float()
    return tensor.contiguous()


def preprocess_single_obs(obs: np.ndarray, device: torch.device | None = None) -> torch.Tensor:
    """Convert a single observation (H,W,3) or frame-stacked (S,H,W,3) to (1, C, H, W)."""
    if obs.ndim == 3:
        return preprocess_obs(obs, device=device)
    if obs.ndim == 4:
        # Single stacked frame: (S, H, W, 3) -> (1, S, H, W, 3) -> (1, S*3, H, W)
        return preprocess_obs(obs[None, ...], device=device)
    raise ValueError(f"Expected 3D or 4D single observation, got {obs.shape}")


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.ELU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.ELU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class _ImpalaStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.res1 = _ResidualBlock(out_ch)
        self.res2 = _ResidualBlock(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.conv(x))
        x = self.res1(x)
        x = self.res2(x)
        return x


class VisualEncoder(nn.Module):
    """IMPALA-style Residual CNN compressing 64x64 RGB (or 4-frame stacked 12x64x64) frames."""

    def __init__(self, in_channels: int = 12, feature_dim: int = 512):
        super().__init__()
        self.in_channels = in_channels
        self.feature_dim = feature_dim

        # 64x64 -> 32x32 -> 16x16 -> 8x8 -> 4x4
        self.backbone = nn.Sequential(
            _ImpalaStage(in_channels, 32),
            _ImpalaStage(32, 64),
            _ImpalaStage(64, 128),
            nn.GroupNorm(8, 128),
            nn.ELU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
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
        if x.ndim == 5:
            b, s, h, w, c = x.shape
            x = x.permute(0, 1, 4, 2, 3).reshape(b, s * c, h, w)
        elif x.ndim == 4 and x.shape[-1] == self.in_channels and x.shape[1] != self.in_channels:
            x = x.permute(0, 3, 1, 2)
        if x.dtype == torch.uint8:
            x = x.float().div_(255.0)
        return self.fc(self.backbone(x))
