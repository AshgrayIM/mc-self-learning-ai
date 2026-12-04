"""Integrated Self-Learning Agent: Visual CNN + Dueling Double DQN + ICM + Dual-Memory Sleep Consolidation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mc_ai.memory.consolidation import MemoryConsolidator
from mc_ai.memory.replay_buffer import DualMemoryReplayBuffer
from mc_ai.models.encoder import preprocess_obs
from mc_ai.models.icm import IntrinsicCuriosityModule, RunningRewardNormalizer
from mc_ai.models.q_network import DuelingQNetwork


@dataclass
class AgentConfig:
    num_actions: int = 12
    feature_dim: int = 256
    hidden_dim: int = 256
    gamma: float = 0.99
    q_lr: float = 3e-4
    icm_lr: float = 3e-4
    icm_beta: float = 0.2
    intrinsic_reward_scale: float = 1.0
    extrinsic_reward_weight: float = 0.0  # Pure intrinsic curiosity by default
    batch_size: int = 64
    short_term_capacity: int = 20_000
    long_term_capacity: int = 20_000
    long_term_ratio: float = 0.35
    sleep_long_term_ratio: float = 0.5
    sleep_distill_coef: float = 0.25
    sleep_steps: int = 32
    target_tau: float = 0.01
    eps_start: float = 0.9
    eps_end: float = 0.1
    eps_decay_steps: int = 10_000
    max_grad_norm: float = 5.0
    seed: int = 42


class SelfLearningAgent:
    """Curiosity-driven Minecraft exploration agent with memory consolidation."""

    def __init__(self, config: AgentConfig, device: Optional[torch.device] = None):
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        self.q_net = DuelingQNetwork(
            num_actions=config.num_actions,
            feature_dim=config.feature_dim,
            hidden_dim=config.hidden_dim,
        ).to(self.device)
        self.target_q_net = DuelingQNetwork(
            num_actions=config.num_actions,
            feature_dim=config.feature_dim,
            hidden_dim=config.hidden_dim,
        ).to(self.device)
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.target_q_net.eval()

        self.icm = IntrinsicCuriosityModule(
            num_actions=config.num_actions,
            feature_dim=config.feature_dim,
            hidden_dim=config.hidden_dim,
            beta=config.icm_beta,
            reward_scale=config.intrinsic_reward_scale,
        ).to(self.device)

        self.q_optimizer = torch.optim.Adam(self.q_net.parameters(), lr=config.q_lr)
        self.icm_optimizer = torch.optim.Adam(self.icm.parameters(), lr=config.icm_lr)
        self.reward_normalizer = RunningRewardNormalizer(clip=5.0)

        self.replay_buffer = DualMemoryReplayBuffer(
            short_term_capacity=config.short_term_capacity,
            long_term_capacity=config.long_term_capacity,
            seed=config.seed,
        )
        self.consolidator = MemoryConsolidator(
            gamma=config.gamma,
            distill_coef=config.sleep_distill_coef,
            long_term_ratio=config.sleep_long_term_ratio,
            max_grad_norm=config.max_grad_norm,
        )

        self.total_steps = 0
        self.total_episodes = 0
        self.sleep_cycles = 0

    @property
    def epsilon(self) -> float:
        frac = min(1.0, self.total_steps / max(1, self.config.eps_decay_steps))
        return self.config.eps_start + frac * (self.config.eps_end - self.config.eps_start)

    @torch.no_grad()
    def select_action(self, pov_uint8: np.ndarray, greedy: bool = False) -> int:
        if not greedy and np.random.rand() < self.epsilon:
            return int(np.random.randint(0, self.config.num_actions))
        self.q_net.eval()
        obs_t = preprocess_obs(pov_uint8, device=self.device)
        q_vals = self.q_net(obs_t)
        self.q_net.train()
        return int(q_vals.argmax(dim=-1).item())

    def compute_curiosity_reward(
        self,
        obs_uint8: np.ndarray,
        action: int,
        next_obs_uint8: np.ndarray,
    ) -> tuple[float, float]:
        """Compute raw and running-normalized intrinsic curiosity reward."""
        obs_t = preprocess_obs(obs_uint8, device=self.device)
        next_obs_t = preprocess_obs(next_obs_uint8, device=self.device)
        act_t = torch.tensor([action], dtype=torch.long, device=self.device)

        raw_reward_t = self.icm.compute_intrinsic_reward(obs_t, next_obs_t, act_t)
        self.reward_normalizer.update(raw_reward_t)
        norm_reward_t = self.reward_normalizer.normalize(raw_reward_t)
        return float(raw_reward_t.item()), float(norm_reward_t.item())

    def observe(
        self,
        obs_uint8: np.ndarray,
        action: int,
        extrinsic_reward: float,
        next_obs_uint8: np.ndarray,
        done: bool,
    ) -> Dict[str, float]:
        """Score transition with ICM curiosity and store into dual-memory replay buffer."""
        raw_int, norm_int = self.compute_curiosity_reward(obs_uint8, action, next_obs_uint8)
        combined_reward = norm_int + self.config.extrinsic_reward_weight * float(extrinsic_reward)

        self.replay_buffer.add(
            obs=obs_uint8,
            action=action,
            reward=combined_reward,
            next_obs=next_obs_uint8,
            done=done,
            curiosity=raw_int,
        )
        self.total_steps += 1
        return {
            "raw_intrinsic_reward": raw_int,
            "norm_intrinsic_reward": norm_int,
            "combined_reward": combined_reward,
        }

    def wake_update(self) -> Optional[Dict[str, float]]:
        """Single online ('wake') gradient update for both Dueling Double DQN and ICM."""
        if len(self.replay_buffer) < self.config.batch_size:
            return None

        batch = self.replay_buffer.sample(
            batch_size=self.config.batch_size,
            device=self.device,
            long_term_ratio=self.config.long_term_ratio,
        )

        self.q_net.train()
        self.icm.train()

        # 1) Dueling Double DQN update
        q_pred = self.q_net(batch.obs).gather(1, batch.actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_actions = self.q_net(batch.next_obs).argmax(dim=1, keepdim=True)
            next_q = self.target_q_net(batch.next_obs).gather(1, next_actions).squeeze(1)
            td_target = batch.rewards + self.config.gamma * (1.0 - batch.dones) * next_q

        td_loss = F.smooth_l1_loss(q_pred, td_target)
        self.q_optimizer.zero_grad(set_to_none=True)
        td_loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), self.config.max_grad_norm)
        self.q_optimizer.step()

        # Soft target update
        tau = self.config.target_tau
        with torch.no_grad():
            for tgt, src in zip(self.target_q_net.parameters(), self.q_net.parameters()):
                tgt.data.mul_(1.0 - tau).add_(src.data, alpha=tau)

        # 2) ICM update
        icm_out = self.icm(batch.obs, batch.next_obs, batch.actions)
        self.icm_optimizer.zero_grad(set_to_none=True)
        icm_out["icm_loss"].backward()
        nn.utils.clip_grad_norm_(self.icm.parameters(), self.config.max_grad_norm)
        self.icm_optimizer.step()

        return {
            "td_loss": float(td_loss.item()),
            "icm_loss": float(icm_out["icm_loss"].item()),
            "icm_inverse_loss": float(icm_out["inverse_loss"].item()),
            "icm_forward_loss": float(icm_out["forward_loss"].item()),
            "mean_q": float(q_pred.mean().item()),
        }

    def sleep_consolidate(self, num_steps: Optional[int] = None) -> Dict[str, float]:
        """Run periodic offline memory consolidation ('sleep phase')."""
        steps = num_steps if num_steps is not None else self.config.sleep_steps
        metrics = self.consolidator.consolidate(
            q_net=self.q_net,
            target_q_net=self.target_q_net,
            icm=self.icm,
            q_optimizer=self.q_optimizer,
            icm_optimizer=self.icm_optimizer,
            replay_buffer=self.replay_buffer,
            device=self.device,
            num_steps=steps,
            batch_size=self.config.batch_size,
        )
        if metrics["sleep_steps"] > 0:
            self.sleep_cycles += 1
        return metrics

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(self.config),
            "q_net": self.q_net.state_dict(),
            "target_q_net": self.target_q_net.state_dict(),
            "icm": self.icm.state_dict(),
            "q_optimizer": self.q_optimizer.state_dict(),
            "icm_optimizer": self.icm_optimizer.state_dict(),
            "reward_normalizer": self.reward_normalizer.state_dict(),
            "total_steps": self.total_steps,
            "total_episodes": self.total_episodes,
            "sleep_cycles": self.sleep_cycles,
        }
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.q_net.load_state_dict(payload["q_net"])
        self.target_q_net.load_state_dict(payload["target_q_net"])
        self.icm.load_state_dict(payload["icm"])
        self.q_optimizer.load_state_dict(payload["q_optimizer"])
        self.icm_optimizer.load_state_dict(payload["icm_optimizer"])
        self.reward_normalizer.load_state_dict(payload["reward_normalizer"])
        self.total_steps = int(payload.get("total_steps", 0))
        self.total_episodes = int(payload.get("total_episodes", 0))
        self.sleep_cycles = int(payload.get("sleep_cycles", 0))
