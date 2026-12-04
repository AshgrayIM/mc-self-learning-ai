"""Dual-Memory Experience Replay Buffer supporting both single (64,64,3) and stacked (S,64,64,3) uint8 frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch


@dataclass
class TransitionBatch:
    obs: torch.Tensor          # (B, C, 64, 64) float32 in [0, 1]
    actions: torch.Tensor      # (B,) int64
    rewards: torch.Tensor      # (B,) float32
    next_obs: torch.Tensor     # (B, C, 64, 64) float32 in [0, 1]
    dones: torch.Tensor        # (B,) float32


class _NumpyRingBuffer:
    """Compact uint8 transition storage for single or stacked 64x64x3 RGB frames."""

    def __init__(self, capacity: int, obs_shape: Tuple[int, ...] = (4, 64, 64, 3)):
        self.capacity = int(capacity)
        self.obs_shape = tuple(obs_shape)
        self.obs = np.zeros((self.capacity, *self.obs_shape), dtype=np.uint8)
        self.next_obs = np.zeros((self.capacity, *self.obs_shape), dtype=np.uint8)
        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)
        self.salience = np.zeros((self.capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def write_at(
        self,
        idx: int,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        salience: float,
    ) -> None:
        self.obs[idx] = obs
        self.next_obs[idx] = next_obs
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.dones[idx] = 1.0 if done else 0.0
        self.salience[idx] = float(salience)

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        salience: float,
    ) -> None:
        self.write_at(self.ptr, obs, action, reward, next_obs, done, salience)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample_indices(self, batch_size: int, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, self.size, size=batch_size)


class DualMemoryReplayBuffer:
    """Hippocampal-Neocortical style dual replay buffer to mitigate catastrophic forgetting.

    - `short_term`: fast FIFO ring buffer holding recent transitions.
    - `long_term`: reservoir + salience-biased archive preserving diverse past experiences
      and high-discovery/high-curiosity milestones (e.g., first wood/stone mining) across episodes.
    """

    def __init__(
        self,
        short_term_capacity: int = 30_000,
        long_term_capacity: int = 30_000,
        obs_shape: Tuple[int, ...] = (4, 64, 64, 3),
        seed: int = 42,
    ):
        self.short_term = _NumpyRingBuffer(short_term_capacity, obs_shape=obs_shape)
        self.long_term = _NumpyRingBuffer(long_term_capacity, obs_shape=obs_shape)
        self.obs_shape = tuple(obs_shape)
        self.total_added = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.short_term)

    @property
    def long_term_size(self) -> int:
        return len(self.long_term)

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        curiosity: float = 0.0,
    ) -> None:
        # Combine curiosity + discovery reward magnitude as long-term memory salience
        salience = float(curiosity) + max(0.0, float(reward))
        self.short_term.push(obs, action, reward, next_obs, done, salience)
        self.total_added += 1

        if len(self.long_term) < self.long_term.capacity:
            self.long_term.push(obs, action, reward, next_obs, done, salience)
        else:
            j = int(self.rng.integers(0, self.total_added))
            if j < self.long_term.capacity:
                cand = int(self.rng.integers(0, self.long_term.capacity))
                replace_idx = j if self.long_term.salience[j] <= self.long_term.salience[cand] else cand
                self.long_term.write_at(replace_idx, obs, action, reward, next_obs, done, salience)

    @staticmethod
    def _to_nchw(arr: np.ndarray, device: torch.device) -> torch.Tensor:
        t = torch.from_numpy(arr)
        if t.ndim == 4:
            # (B, H, W, 3) -> (B, 3, H, W)
            t = t.permute(0, 3, 1, 2)
        elif t.ndim == 5:
            # (B, S, H, W, 3) -> (B, S*3, H, W)
            b, s, h, w, c = t.shape
            t = t.permute(0, 1, 4, 2, 3).reshape(b, s * c, h, w)
        return t.to(device, non_blocking=True).float().div_(255.0).contiguous()

    def _gather(self, buf: _NumpyRingBuffer, indices: np.ndarray, device: torch.device) -> TransitionBatch:
        obs = self._to_nchw(buf.obs[indices], device)
        next_obs = self._to_nchw(buf.next_obs[indices], device)
        actions = torch.from_numpy(buf.actions[indices]).to(device, non_blocking=True)
        rewards = torch.from_numpy(buf.rewards[indices]).to(device, non_blocking=True)
        dones = torch.from_numpy(buf.dones[indices]).to(device, non_blocking=True)
        return TransitionBatch(obs=obs, actions=actions, rewards=rewards, next_obs=next_obs, dones=dones)

    def sample(
        self,
        batch_size: int,
        device: torch.device,
        long_term_ratio: float = 0.35,
    ) -> TransitionBatch:
        if len(self.short_term) == 0:
            raise RuntimeError("Cannot sample from an empty replay buffer.")

        lt_size = min(int(round(batch_size * long_term_ratio)), len(self.long_term))
        if len(self.long_term) == 0:
            lt_size = 0
        st_size = batch_size - lt_size

        parts = []
        if st_size > 0:
            st_idx = self.short_term.sample_indices(st_size, self.rng)
            parts.append(self._gather(self.short_term, st_idx, device))
        if lt_size > 0:
            lt_idx = self.long_term.sample_indices(lt_size, self.rng)
            parts.append(self._gather(self.long_term, lt_idx, device))

        if len(parts) == 1:
            return parts[0]

        return TransitionBatch(
            obs=torch.cat([p.obs for p in parts], dim=0),
            actions=torch.cat([p.actions for p in parts], dim=0),
            rewards=torch.cat([p.rewards for p in parts], dim=0),
            next_obs=torch.cat([p.next_obs for p in parts], dim=0),
            dones=torch.cat([p.dones for p in parts], dim=0),
        )

    def sample_long_term(self, batch_size: int, device: torch.device) -> TransitionBatch:
        if len(self.long_term) == 0:
            raise RuntimeError("Long-term replay buffer is empty.")
        idx = self.long_term.sample_indices(batch_size, self.rng)
        return self._gather(self.long_term, idx, device)

    def stats(self) -> Dict[str, int]:
        return {
            "short_term_size": len(self.short_term),
            "long_term_size": len(self.long_term),
            "total_added": self.total_added,
        }
