"""Discrete action space & action-repeat wrapper for 3D Minecraft exploration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import gym
import numpy as np


@dataclass(frozen=True)
class DiscreteActionSpec:
    name: str
    keys: Dict[str, int]
    camera: Tuple[float, float] = (0.0, 0.0)  # (pitch_delta, yaw_delta)


EXPLORATION_ACTIONS: List[DiscreteActionSpec] = [
    DiscreteActionSpec("forward", {"forward": 1}),
    DiscreteActionSpec("forward_jump", {"forward": 1, "jump": 1}),
    DiscreteActionSpec("forward_sprint", {"forward": 1, "sprint": 1}),
    DiscreteActionSpec("turn_left", {}, camera=(0.0, -15.0)),
    DiscreteActionSpec("turn_right", {}, camera=(0.0, 15.0)),
    DiscreteActionSpec("forward_left", {"forward": 1}, camera=(0.0, -10.0)),
    DiscreteActionSpec("forward_right", {"forward": 1}, camera=(0.0, 10.0)),
    DiscreteActionSpec("look_up", {}, camera=(-10.0, 0.0)),
    DiscreteActionSpec("look_down", {}, camera=(10.0, 0.0)),
    DiscreteActionSpec("attack", {"attack": 1}),
    DiscreteActionSpec("back", {"back": 1}),
    DiscreteActionSpec("forward_attack", {"forward": 1, "attack": 1}),
]


class DiscreteExplorationWrapper(gym.Wrapper):
    """Maps a compact Discrete(12) action space to MineRL low-level keyboard/camera commands."""

    def __init__(self, env: gym.Env, action_repeat: int = 4):
        super().__init__(env)
        self.action_specs = EXPLORATION_ACTIONS
        self.action_repeat = max(1, int(action_repeat))
        self.action_space = gym.spaces.Discrete(len(self.action_specs))
        self._no_op_template = env.action_space.no_op()

    def to_minerl_action(self, action_idx: int) -> dict:
        spec = self.action_specs[int(action_idx)]
        act = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self._no_op_template.items()}
        for key, val in spec.keys.items():
            if key in act:
                act[key] = val
        if "camera" in act:
            act["camera"] = np.array(spec.camera, dtype=np.float32)
        return act

    def step(self, action_idx: int, on_tick=None):
        minerl_action = self.to_minerl_action(action_idx)
        action_name = self.action_specs[int(action_idx)].name
        total_reward = 0.0
        done = False
        info: dict = {}
        obs = None
        for _ in range(self.action_repeat):
            obs, reward, done, info = self.env.step(minerl_action)
            total_reward += float(reward)
            if on_tick is not None:
                on_tick(obs, action_name)
            if done:
                break
        info = dict(info)
        info["action_name"] = action_name
        return obs, total_reward, done, info
