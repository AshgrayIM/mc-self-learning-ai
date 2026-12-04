"""Integrated Self-Learning Agent (v2): FrameStack IMPALA CNN + Dueling Double DQN + ICM + Dual-Memory Sleep + AMP."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mc_ai.memory.consolidation import MemoryConsolidator
from mc_ai.memory.replay_buffer import DualMemoryReplayBuffer
from mc_ai.models.encoder import preprocess_obs, preprocess_single_obs
from mc_ai.models.icm import IntrinsicCuriosityModule, RunningRewardNormalizer
from mc_ai.models.q_network import DuelingQNetwork


@dataclass
class AgentConfig:
    num_actions: int = 14
    frame_stack: int = 4
    feature_dim: int = 512
    hidden_dim: int = 512
    gamma: float = 0.99
    q_lr: float = 3e-4
    icm_lr: float = 3e-4
    icm_beta: float = 0.2
    intrinsic_reward_scale: float = 1.0
    progression_reward_weight: float = 1.0
    extrinsic_reward_weight: float = 0.0
    batch_size: int = 256
    updates_per_step: int = 2
    short_term_capacity: int = 30_000
    long_term_capacity: int = 30_000
    long_term_ratio: float = 0.35
    sleep_long_term_ratio: float = 0.5
    sleep_distill_coef: float = 0.25
    sleep_steps: int = 48
    target_tau: float = 0.01
    eps_start: float = 0.85
    eps_end: float = 0.08
    eps_decay_steps: int = 15_000
    max_grad_norm: float = 5.0
    use_amp: bool = True
    seed: int = 42


class SelfLearningAgent:
    """Curiosity + self-progression Minecraft agent with IMPALA CNN, bfloat16 AMP, and sleep consolidation."""

    def __init__(self, config: AgentConfig, device: Optional[torch.device] = None):
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")

        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        self.in_channels = 3 * max(1, int(config.frame_stack))
        obs_shape = (config.frame_stack, 64, 64, 3) if config.frame_stack > 1 else (64, 64, 3)

        self.q_net = DuelingQNetwork(
            num_actions=config.num_actions,
            in_channels=self.in_channels,
            feature_dim=config.feature_dim,
            hidden_dim=config.hidden_dim,
        ).to(self.device)
        self.target_q_net = DuelingQNetwork(
            num_actions=config.num_actions,
            in_channels=self.in_channels,
            feature_dim=config.feature_dim,
            hidden_dim=config.hidden_dim,
        ).to(self.device)
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.target_q_net.eval()

        self.icm = IntrinsicCuriosityModule(
            num_actions=config.num_actions,
            in_channels=self.in_channels,
            feature_dim=config.feature_dim,
            hidden_dim=config.hidden_dim,
            beta=config.icm_beta,
            reward_scale=config.intrinsic_reward_scale,
        ).to(self.device)

        self.q_optimizer = torch.optim.AdamW(self.q_net.parameters(), lr=config.q_lr, weight_decay=1e-5)
        self.icm_optimizer = torch.optim.AdamW(self.icm.parameters(), lr=config.icm_lr, weight_decay=1e-5)
        self.reward_normalizer = RunningRewardNormalizer(clip=5.0)

        self.replay_buffer = DualMemoryReplayBuffer(
            short_term_capacity=config.short_term_capacity,
            long_term_capacity=config.long_term_capacity,
            obs_shape=obs_shape,
            seed=config.seed,
        )
        self.consolidator = MemoryConsolidator(
            gamma=config.gamma,
            distill_coef=config.sleep_distill_coef,
            long_term_ratio=config.sleep_long_term_ratio,
            max_grad_norm=config.max_grad_norm,
            use_amp=config.use_amp,
        )

        self.total_steps = 0
        self.total_episodes = 0
        self.sleep_cycles = 0
        self.unlocked_achievements: set[str] = set()
        self.recorded_highlights: set[str] = set()

    def _autocast(self):
        if self.config.use_amp and self.device.type == "cuda":
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    @property
    def epsilon(self) -> float:
        frac = min(1.0, self.total_steps / max(1, self.config.eps_decay_steps))
        return self.config.eps_start + frac * (self.config.eps_end - self.config.eps_start)

    @torch.no_grad()
    def select_action(self, obs_uint8: np.ndarray, greedy: bool = False) -> int:
        if not greedy and np.random.rand() < self.epsilon:
            return int(np.random.randint(0, self.config.num_actions))
        self.q_net.eval()
        obs_t = preprocess_single_obs(obs_uint8, device=self.device)
        with self._autocast():
            q_vals = self.q_net(obs_t)
        self.q_net.train()
        return int(q_vals.argmax(dim=-1).item())

    @torch.no_grad()
    def select_actions_batch(self, obs_batch: np.ndarray, greedy: bool = False) -> List[int]:
        """Batched GPU action selection for N parallel environments."""
        n = obs_batch.shape[0]
        self.q_net.eval()
        obs_t = preprocess_obs(obs_batch, device=self.device)
        with self._autocast():
            greedy_actions = self.q_net(obs_t).argmax(dim=-1).cpu().tolist()
        self.q_net.train()

        if greedy:
            return [int(a) for a in greedy_actions]

        eps = self.epsilon
        return [
            int(np.random.randint(0, self.config.num_actions)) if np.random.rand() < eps else int(a)
            for a in greedy_actions
        ]

    def observe(
        self,
        obs_uint8: np.ndarray,
        action: int,
        extrinsic_reward: float,
        next_obs_uint8: np.ndarray,
        done: bool,
        progression_reward: float = 0.0,
    ) -> Dict[str, float]:
        obs_t = preprocess_single_obs(obs_uint8, device=self.device)
        next_obs_t = preprocess_single_obs(next_obs_uint8, device=self.device)
        act_t = torch.tensor([action], dtype=torch.long, device=self.device)

        with self._autocast():
            raw_reward_t = self.icm.compute_intrinsic_reward(obs_t, next_obs_t, act_t)
        self.reward_normalizer.update(raw_reward_t)
        norm_reward_t = self.reward_normalizer.normalize(raw_reward_t)

        raw_int = float(raw_reward_t.item())
        norm_int = float(norm_reward_t.item())
        combined_reward = (
            norm_int
            + self.config.progression_reward_weight * float(progression_reward)
            + self.config.extrinsic_reward_weight * float(extrinsic_reward)
        )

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
            "progression_reward": float(progression_reward),
            "combined_reward": combined_reward,
        }

    def observe_batch(
        self,
        obs_batch: np.ndarray,
        actions: List[int],
        extrinsic_rewards: List[float],
        next_obs_batch: np.ndarray,
        dones: List[bool],
        progression_rewards: List[float],
    ) -> List[Dict[str, float]]:
        """Score N parallel transitions in a single batched GPU ICM pass and store in dual replay."""
        obs_t = preprocess_obs(obs_batch, device=self.device)
        next_obs_t = preprocess_obs(next_obs_batch, device=self.device)
        act_t = torch.tensor(actions, dtype=torch.long, device=self.device)

        with self._autocast():
            raw_rewards_t = self.icm.compute_intrinsic_reward(obs_t, next_obs_t, act_t)
        self.reward_normalizer.update(raw_rewards_t)
        norm_rewards_t = self.reward_normalizer.normalize(raw_rewards_t)

        raw_list = raw_rewards_t.cpu().tolist()
        norm_list = norm_rewards_t.cpu().tolist()

        results: List[Dict[str, float]] = []
        for i in range(len(actions)):
            raw_int = float(raw_list[i])
            norm_int = float(norm_list[i])
            prog_r = float(progression_rewards[i])
            ext_r = float(extrinsic_rewards[i])
            combined = (
                norm_int
                + self.config.progression_reward_weight * prog_r
                + self.config.extrinsic_reward_weight * ext_r
            )
            self.replay_buffer.add(
                obs=obs_batch[i],
                action=actions[i],
                reward=combined,
                next_obs=next_obs_batch[i],
                done=dones[i],
                curiosity=raw_int,
            )
            self.total_steps += 1
            results.append(
                {
                    "raw_intrinsic_reward": raw_int,
                    "norm_intrinsic_reward": norm_int,
                    "progression_reward": prog_r,
                    "combined_reward": combined,
                }
            )
        return results

    def wake_update(self, num_updates: Optional[int] = None) -> Optional[Dict[str, float]]:
        """Online ('wake') gradient updates for Dueling Double DQN and ICM using bfloat16 AMP."""
        if len(self.replay_buffer) < self.config.batch_size:
            return None

        updates = num_updates if num_updates is not None else self.config.updates_per_step
        td_losses, icm_losses, inv_losses, fwd_losses, mean_qs = [], [], [], [], []

        self.q_net.train()
        self.icm.train()

        for _ in range(max(1, updates)):
            batch = self.replay_buffer.sample(
                batch_size=self.config.batch_size,
                device=self.device,
                long_term_ratio=self.config.long_term_ratio,
            )

            with self._autocast():
                q_pred = self.q_net(batch.obs).gather(1, batch.actions.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    next_actions = self.q_net(batch.next_obs).argmax(dim=1, keepdim=True)
                    next_q = self.target_q_net(batch.next_obs).gather(1, next_actions).squeeze(1)
                    td_target = batch.rewards + self.config.gamma * (1.0 - batch.dones) * next_q
                td_loss = F.smooth_l1_loss(q_pred.float(), td_target.float())

            self.q_optimizer.zero_grad(set_to_none=True)
            td_loss.backward()
            nn.utils.clip_grad_norm_(self.q_net.parameters(), self.config.max_grad_norm)
            self.q_optimizer.step()

            tau = self.config.target_tau
            with torch.no_grad():
                for tgt, src in zip(self.target_q_net.parameters(), self.q_net.parameters()):
                    tgt.data.mul_(1.0 - tau).add_(src.data, alpha=tau)

            with self._autocast():
                icm_out = self.icm(batch.obs, batch.next_obs, batch.actions)
            self.icm_optimizer.zero_grad(set_to_none=True)
            icm_out["icm_loss"].backward()
            nn.utils.clip_grad_norm_(self.icm.parameters(), self.config.max_grad_norm)
            self.icm_optimizer.step()

            td_losses.append(float(td_loss.item()))
            icm_losses.append(float(icm_out["icm_loss"].item()))
            inv_losses.append(float(icm_out["inverse_loss"].item()))
            fwd_losses.append(float(icm_out["forward_loss"].item()))
            mean_qs.append(float(q_pred.float().mean().item()))

        return {
            "td_loss": float(np.mean(td_losses)),
            "icm_loss": float(np.mean(icm_losses)),
            "icm_inverse_loss": float(np.mean(inv_losses)),
            "icm_forward_loss": float(np.mean(fwd_losses)),
            "mean_q": float(np.mean(mean_qs)),
        }

    def sleep_consolidate(self, num_steps: Optional[int] = None) -> Dict[str, float]:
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
            "unlocked_achievements": sorted(self.unlocked_achievements),
            "recorded_highlights": sorted(self.recorded_highlights),
        }
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        saved_cfg = payload.get("config", {})
        if (
            saved_cfg.get("num_actions") != self.config.num_actions
            or saved_cfg.get("frame_stack") != self.config.frame_stack
            or saved_cfg.get("feature_dim") != self.config.feature_dim
        ):
            raise RuntimeError(
                f"Checkpoint architecture mismatch ({path}): saved={saved_cfg}, current={asdict(self.config)}. "
                "Use a new --run-name or pass --no-resume."
            )
        self.q_net.load_state_dict(payload["q_net"])
        self.target_q_net.load_state_dict(payload["target_q_net"])
        self.icm.load_state_dict(payload["icm"])
        self.q_optimizer.load_state_dict(payload["q_optimizer"])
        self.icm_optimizer.load_state_dict(payload["icm_optimizer"])
        self.reward_normalizer.load_state_dict(payload["reward_normalizer"])
        self.total_steps = int(payload.get("total_steps", 0))
        self.total_episodes = int(payload.get("total_episodes", 0))
        self.sleep_cycles = int(payload.get("sleep_cycles", 0))
        self.unlocked_achievements = set(payload.get("unlocked_achievements", []))
        self.recorded_highlights = set(payload.get("recorded_highlights", []))
