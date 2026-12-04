"""Periodic Offline Sleep / Consolidation Phase to mitigate catastrophic forgetting."""

from __future__ import annotations

import copy
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from mc_ai.memory.replay_buffer import DualMemoryReplayBuffer
from mc_ai.models.icm import IntrinsicCuriosityModule


class MemoryConsolidator:
    """Performs periodic offline replay ("sleep phase") combining:

    1. Interleaved short-term + long-term Double DQN Bellman replay.
    2. Self-distillation (functional regularization) on long-term anchor memories
       against a frozen pre-sleep teacher snapshot to prevent catastrophic forgetting.
    3. Offline ICM dynamics consolidation so curiosity remains calibrated across old & new scenes.
    """

    def __init__(
        self,
        gamma: float = 0.99,
        distill_coef: float = 0.25,
        long_term_ratio: float = 0.5,
        max_grad_norm: float = 5.0,
    ):
        self.gamma = gamma
        self.distill_coef = distill_coef
        self.long_term_ratio = long_term_ratio
        self.max_grad_norm = max_grad_norm

    def consolidate(
        self,
        q_net: nn.Module,
        target_q_net: nn.Module,
        icm: IntrinsicCuriosityModule,
        q_optimizer: torch.optim.Optimizer,
        icm_optimizer: torch.optim.Optimizer,
        replay_buffer: DualMemoryReplayBuffer,
        device: torch.device,
        num_steps: int = 32,
        batch_size: int = 64,
    ) -> Dict[str, float]:
        if len(replay_buffer) < batch_size:
            return {
                "sleep_td_loss": 0.0,
                "sleep_distill_loss": 0.0,
                "sleep_icm_loss": 0.0,
                "sleep_steps": 0.0,
            }

        # Freeze pre-sleep Q-network snapshot as a functional teacher for long-term anchors
        teacher_q = copy.deepcopy(q_net).to(device)
        teacher_q.eval()
        for param in teacher_q.parameters():
            param.requires_grad_(False)

        q_net.train()
        icm.train()

        td_losses = []
        distill_losses = []
        icm_losses = []

        for _ in range(num_steps):
            batch = replay_buffer.sample(
                batch_size=batch_size,
                device=device,
                long_term_ratio=self.long_term_ratio,
            )

            # 1) Double DQN TD loss on interleaved short+long memory
            q_values = q_net(batch.obs)
            q_pred = q_values.gather(1, batch.actions.unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                next_actions = q_net(batch.next_obs).argmax(dim=1, keepdim=True)
                next_q = target_q_net(batch.next_obs).gather(1, next_actions).squeeze(1)
                td_target = batch.rewards + self.gamma * (1.0 - batch.dones) * next_q

            td_loss = F.smooth_l1_loss(q_pred, td_target)

            # 2) Long-term anchor functional distillation loss (forgetting barrier)
            if replay_buffer.long_term_size >= batch_size // 2:
                anchor = replay_buffer.sample_long_term(batch_size // 2, device=device)
                student_anchor_q = q_net(anchor.obs)
                with torch.no_grad():
                    teacher_anchor_q = teacher_q(anchor.obs)
                distill_loss = F.mse_loss(student_anchor_q, teacher_anchor_q)
            else:
                distill_loss = torch.zeros((), device=device)

            total_q_loss = td_loss + self.distill_coef * distill_loss

            q_optimizer.zero_grad(set_to_none=True)
            total_q_loss.backward()
            nn.utils.clip_grad_norm_(q_net.parameters(), self.max_grad_norm)
            q_optimizer.step()

            # 3) Offline ICM consolidation on the same interleaved batch
            icm_out = icm(batch.obs, batch.next_obs, batch.actions)
            icm_optimizer.zero_grad(set_to_none=True)
            icm_out["icm_loss"].backward()
            nn.utils.clip_grad_norm_(icm.parameters(), self.max_grad_norm)
            icm_optimizer.step()

            td_losses.append(float(td_loss.item()))
            distill_losses.append(float(distill_loss.item()))
            icm_losses.append(float(icm_out["icm_loss"].item()))

        # Sync target network after sleep consolidation
        target_q_net.load_state_dict(q_net.state_dict())

        return {
            "sleep_td_loss": sum(td_losses) / max(len(td_losses), 1),
            "sleep_distill_loss": sum(distill_losses) / max(len(distill_losses), 1),
            "sleep_icm_loss": sum(icm_losses) / max(len(icm_losses), 1),
            "sleep_steps": float(num_steps),
        }
