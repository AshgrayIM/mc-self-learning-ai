"""Purposeful macro actions for the VLM-guided Minecraft agent with soft pitch guard & per-tick hooks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class VLMActionSpec:
    name: str
    description_ko: str
    keys: Dict[str, int]
    total_camera: Tuple[float, float] = (0.0, 0.0)  # Total (pitch_deg, yaw_deg) across the action
    default_duration_sec: float = 1.5
    min_duration_sec: float = 0.4
    max_duration_sec: float = 3.5


VLM_ACTION_SPECS: List[VLMActionSpec] = [
    VLMActionSpec("walk_forward", "앞으로 천천히 이동", {"forward": 1}, default_duration_sec=1.5),
    VLMActionSpec("sprint_forward", "앞으로 빠르게 달리기 (탐험/도망)", {"forward": 1, "sprint": 1}, default_duration_sec=2.0),
    VLMActionSpec("jump_forward", "점프하며 앞으로 이동 (언덕/장애물 넘기)", {"forward": 1, "jump": 1}, default_duration_sec=1.5),
    VLMActionSpec("mine_front", "정면 블록을 끝까지 계속 캐기 (나무/흙/돌)", {"attack": 1}, default_duration_sec=3.0, max_duration_sec=4.0),
    VLMActionSpec("approach_and_mine", "앞으로 다가가며 정면 블록 계속 캐기", {"forward": 1, "attack": 1}, default_duration_sec=2.5, max_duration_sec=4.0),
    VLMActionSpec("attack_target", "앞의 대상(동물/몬스터) 공격하기", {"forward": 1, "attack": 1}, default_duration_sec=1.2),
    VLMActionSpec("turn_left", "왼쪽으로 35도 시선 돌리기", {}, total_camera=(0.0, -35.0), default_duration_sec=0.5, max_duration_sec=1.0),
    VLMActionSpec("turn_right", "오른쪽으로 35도 시선 돌리기", {}, total_camera=(0.0, 35.0), default_duration_sec=0.5, max_duration_sec=1.0),
    VLMActionSpec("turn_around", "뒤로 180도 돌아보기 (위험 회피/방향 전환)", {}, total_camera=(0.0, 180.0), default_duration_sec=0.8, max_duration_sec=1.2),
    VLMActionSpec("look_up", "시선 약간 위로 올리기", {}, total_camera=(-18.0, 0.0), default_duration_sec=0.4, max_duration_sec=0.8),
    VLMActionSpec("look_down", "시선 약간 아래로 내리기", {}, total_camera=(18.0, 0.0), default_duration_sec=0.4, max_duration_sec=0.8),
    VLMActionSpec("use_item", "우클릭 상호작용/사용/설치", {"use": 1}, default_duration_sec=0.5, max_duration_sec=1.0),
    VLMActionSpec("strafe_left", "왼쪽으로 게걸음 이동", {"left": 1}, default_duration_sec=1.0),
    VLMActionSpec("strafe_right", "오른쪽으로 게걸음 이동", {"right": 1}, default_duration_sec=1.0),
]

VLM_ACTION_MAP: Dict[str, VLMActionSpec] = {spec.name: spec for spec in VLM_ACTION_SPECS}


def format_action_menu_for_prompt() -> str:
    return "\n".join(f"- {s.name}: {s.description_ko} (기본 {s.default_duration_sec:.1f}초)" for s in VLM_ACTION_SPECS)


class VLMActionExecutor:
    """Executes VLM-selected high-level actions tick-by-tick on MineRL with soft pitch guard."""

    def __init__(self, env, pitch_min: float = -45.0, pitch_max: float = 55.0):
        self.env = env
        self.pitch_min = float(pitch_min)
        self.pitch_max = float(pitch_max)
        self._no_op_template = env.action_space.no_op()
        self.last_pitch: float = 0.0

    def update_pitch(self, obs: dict) -> float:
        loc = obs.get("location_stats")
        if isinstance(loc, dict) and "pitch" in loc:
            self.last_pitch = float(loc["pitch"])
        return self.last_pitch

    def execute(
        self,
        action_name: str,
        duration_sec: Optional[float] = None,
        on_tick: Optional[Callable[[dict, str], None]] = None,
    ) -> Tuple[dict, float, bool, dict, int]:
        spec = VLM_ACTION_MAP.get(action_name, VLM_ACTION_MAP["walk_forward"])
        dur = spec.default_duration_sec if duration_sec is None else float(duration_sec)
        dur = max(spec.min_duration_sec, min(spec.max_duration_sec, dur))
        num_ticks = max(4, int(round(dur * 20.0)))

        pitch_total, yaw_total = spec.total_camera
        if self.last_pitch <= self.pitch_min and pitch_total < 0.0:
            pitch_total = 0.0
        elif self.last_pitch >= self.pitch_max and pitch_total > 0.0:
            pitch_total = 0.0

        # Smooth camera turn over the first few ticks (so mining/walking stays steady afterward)
        cam_ticks = min(num_ticks, 8)
        pitch_per_tick = pitch_total / cam_ticks if cam_ticks > 0 else 0.0
        yaw_per_tick = yaw_total / cam_ticks if cam_ticks > 0 else 0.0

        total_reward = 0.0
        done = False
        info: dict = {}
        obs: dict = {}
        ticks_ran = 0

        for t in range(num_ticks):
            act = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self._no_op_template.items()}
            for key, val in spec.keys.items():
                if key in act:
                    act[key] = val
            if "camera" in act:
                if t < cam_ticks:
                    act["camera"] = np.array([pitch_per_tick, yaw_per_tick], dtype=np.float32)
                else:
                    act["camera"] = np.array([0.0, 0.0], dtype=np.float32)

            obs, reward, done, info = self.env.step(act)
            ticks_ran += 1
            self.update_pitch(obs)
            total_reward += float(reward)
            if on_tick is not None:
                on_tick(obs, spec.name)
            if done:
                break

        return obs, total_reward, done, info, ticks_ran
