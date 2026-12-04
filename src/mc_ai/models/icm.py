"""Intrinsic Curiosity Module (ICM) for reward-free self-supervised exploration."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from mc_ai.models.encoder import VisualEncoder


class RunningRewardNormalizer:
    """Tracks running mean/variance of intrinsic rewards for stable RL scaling."""

    def __init__(self, eps: float = 1e-4, clip: float = 5.0):
        self.mean = 0.0
        self.var = 1.0
        self.count = eps
        self.clip = clip

    def update(self, values: torch.Tensor) -> None:
        arr = values.detach().float().cpu()
        batch_count = arr.numel()
        if batch_count == 0:
            return
        batch_mean = float(arr.mean().item())
        batch_var = float(arr.var(unbiased=False).item())

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        # Scale by running RMS so average curiosity stays near ~1.0 while spikes remain sharp
        rms = ((self.mean ** 2 + self.var) ** 0.5) + 1e-6
        return torch.clamp(values / rms, 0.0, self.clip)

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count, "clip": self.clip}

    def load_state_dict(self, state: dict) -> None:
        self.mean = float(state["mean"])
        self.var = float(state["var"])
        self.count = float(state["count"])
        self.clip = float(state["clip"])


class IntrinsicCuriosityModule(nn.Module):
    """ICM (Pathak et al., 2017): Inverse + Forward dynamics in learned feature space.

    - Inverse model: predicts action a_t from (phi(s_t), phi(s_{t+1})) to filter out
      uncontrollable environmental noise.
    - Forward model: predicts phi(s_{t+1}) from (phi(s_t), a_t); its MSE serves as
      the intrinsic curiosity reward driving exploration.
    """

    def __init__(
        self,
        num_actions: int,
        feature_dim: int = 256,
        hidden_dim: int = 256,
        beta: float = 0.2,
        reward_scale: float = 1.0,
    ):
        super().__init__()
        self.num_actions = num_actions
        self.feature_dim = feature_dim
        self.beta = beta
        self.reward_scale = reward_scale

        # Dedicated ICM feature encoder to avoid RL gradient interference
        self.encoder = VisualEncoder(in_channels=3, feature_dim=feature_dim)

        self.inverse_net = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.ELU(inplace=True),
            nn.Linear(hidden_dim, num_actions),
        )

        self.forward_net = nn.Sequential(
            nn.Linear(feature_dim + num_actions, hidden_dim),
            nn.ELU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(inplace=True),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(
        self,
        obs: torch.Tensor,
        next_obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        phi_s = self.encoder(obs)
        phi_next = self.encoder(next_obs)

        # Inverse dynamics: predict executed action from feature transition
        inv_input = torch.cat([phi_s, phi_next], dim=-1)
        action_logits = self.inverse_net(inv_input)
        inverse_loss = F.cross_entropy(action_logits, actions.long())

        # Forward dynamics: predict next feature vector from (phi(s), one_hot(a))
        action_onehot = F.one_hot(actions.long(), num_classes=self.num_actions).float()
        fwd_input = torch.cat([phi_s, action_onehot], dim=-1)
        pred_phi_next = self.forward_net(fwd_input)

        # Per-sample prediction error = intrinsic curiosity signal
        per_sample_mse = 0.5 * F.mse_loss(pred_phi_next, phi_next.detach(), reduction="none").mean(dim=-1)
        forward_loss = per_sample_mse.mean()

        icm_loss = (1.0 - self.beta) * inverse_loss + self.beta * forward_loss
        intrinsic_reward = self.reward_scale * per_sample_mse.detach()

        return {
            "icm_loss": icm_loss,
            "inverse_loss": inverse_loss,
            "forward_loss": forward_loss,
            "intrinsic_reward": intrinsic_reward,
        }

    @torch.no_grad()
    def compute_intrinsic_reward(
        self,
        obs: torch.Tensor,
        next_obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        self.eval()
        out = self.forward(obs, next_obs, actions)
        self.train()
        return out["intrinsic_reward"]
