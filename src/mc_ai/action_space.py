"""Discrete action space with smooth camera splitting, soft pitch guard, and sustained mining actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import gym
import numpy as np


@dataclass(frozen=True)
class DiscreteActionSpec:
    name: str
    keys: Dict[str, int]
    camera: Tuple[float, float] = (0.0, 0.0)  # Total (pitch_delta, yaw_delta) across the decision step
    repeat_override: Optional[int] = None


# 14-action progression & exploration action set:
# - Camera deltas are split evenly across ticks (preventing 40-60 deg snap-turns)
# - Soft pitch guard keeps gaze in [-35, +45] deg so the agent stops getting stuck staring at sky/ground
# - `mine_hold` holds attack for 12 ticks (0.6s) so blocks (leaves, dirt, wood logs) actually break
EXPLORATION_ACTIONS: List[DiscreteActionSpec] = [
    DiscreteActionSpec("forward", {"forward": 1}),
    DiscreteActionSpec("forward_jump", {"forward": 1, "jump": 1}),
    DiscreteActionSpec("forward_sprint", {"forward": 1, "sprint": 1}),
    DiscreteActionSpec("turn_left", {}, camera=(0.0, -14.0)),
    DiscreteActionSpec("turn_right", {}, camera=(0.0, 14.0)),
    DiscreteActionSpec("forward_left", {"forward": 1}, camera=(0.0, -10.0)),
    DiscreteActionSpec("forward_right", {"forward": 1}, camera=(0.0, 10.0)),
    DiscreteActionSpec("look_up", {}, camera=(-8.0, 0.0)),
    DiscreteActionSpec("look_down", {}, camera=(8.0, 0.0)),
    DiscreteActionSpec("mine_hold", {"attack": 1}, repeat_override=12),
    DiscreteActionSpec("forward_mine", {"forward": 1, "attack": 1}, repeat_override=8),
    DiscreteActionSpec("use", {"use": 1}),
    DiscreteActionSpec("strafe_left", {"left": 1}),
    DiscreteActionSpec("strafe_right", {"right": 1}),
]


class DiscreteExplorationWrapper(gym.Wrapper):
    """Maps Discrete(14) actions to MineRL commands with smooth camera splitting and soft pitch guard."""

    def __init__(
        self,
        env: gym.Env,
        action_repeat: int = 4,
        pitch_min: float = -35.0,
        pitch_max: float = 45.0,
    ):
        super().__init__(env)
        self.action_specs = EXPLORATION_ACTIONS
        self.action_repeat = max(1, int(action_repeat))
        self.pitch_min = float(pitch_min)
        self.pitch_max = float(pitch_max)
        self.action_space = gym.spaces.Discrete(len(self.action_specs))
        self._no_op_template = env.action_space.no_op()
        self._last_pitch: float = 0.0

    def _update_pitch_from_obs(self, obs: dict) -> None:
        loc = obs.get("location_stats")
        if isinstance(loc, dict) and "pitch" in loc:
            self._last_pitch = float(loc["pitch"])

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._last_pitch = 0.0
        self._update_pitch_from_obs(obs)
        return obs

    def to_minerl_action(self, action_idx: int, num_ticks: int) -> dict:
        spec = self.action_specs[int(action_idx)]
        act = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self._no_op_template.items()}
        for key, val in spec.keys.items():
            if key in act:
                act[key] = val

        if "camera" in act:
            pitch_total, yaw_total = spec.camera
            # Soft pitch guard: prevent staring vertically at sky (< pitch_min) or feet (> pitch_max)
            if self._last_pitch <= self.pitch_min and pitch_total <= 0.0:
                pitch_total = min(6.0, self.pitch_min - self._last_pitch + 2.0)
            elif self._last_pitch >= self.pitch_max and pitch_total >= 0.0:
                pitch_total = max(-6.0, self.pitch_max - self._last_pitch - 2.0)

            ticks = max(1, num_ticks)
            act["camera"] = np.array([pitch_total / ticks, yaw_total / ticks], dtype=np.float32)
        return act

    def step(self, action_idx: int, on_tick=None):
        spec = self.action_specs[int(action_idx)]
        num_ticks = spec.repeat_override if spec.repeat_override is not None else self.action_repeat
        minerl_action = self.to_minerl_action(action_idx, num_ticks)

        total_reward = 0.0
        done = False
        info: dict = {}
        obs = None
        for _ in range(num_ticks):
            obs, reward, done, info = self.env.step(minerl_action)
            self._update_pitch_from_obs(obs)
            total_reward += float(reward)
            if on_tick is not None:
                on_tick(obs, spec.name)
            if done:
                break

        info = dict(info)
        info["action_name"] = spec.name
        info["ticks_executed"] = num_ticks
        info["pitch"] = self._last_pitch
        return obs, total_reward, done, info
