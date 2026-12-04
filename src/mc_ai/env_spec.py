"""Minecraft 1.16.5 exploration & progression environment with 256x256 GLFW-safe rendering, 64x64 RGB, and 4-frame stack."""

from __future__ import annotations

from collections import deque
from typing import List, Optional, Tuple

import cv2
import gym
import minerl.herobraine.hero.handlers as handlers
import numpy as np
from minerl.herobraine.env_specs.human_controls import HumanControlEnvSpec
from minerl.herobraine.hero.handler import Handler
from minerl.herobraine.hero.handlers.translation import TranslationHandler

DEFAULT_ENV_ID = "MineRLExplore64-v0"
PROGRESS_ENV_ID = "MineRLProgress64-v0"


class Exploration64EnvSpec(HumanControlEnvSpec):
    """Minecraft 1.16.5 spec compatible with MineRL 1.0.2.

    Renders at 256x256 (avoiding Windows GLFW minimum window width freeze) and outputs
    64x64x3 RGB frames via ResizePOVWrapper. When `enable_progression_stats=True`,
    exposes mine_block/pickup/craft_item/use_item/kill_entity stats for intrinsic discovery rewards.
    """

    def __init__(
        self,
        name: str = PROGRESS_ENV_ID,
        resolution: Tuple[int, int] = (256, 256),
        max_episode_steps: Optional[int] = None,
        allow_passage_of_time: bool = True,
        allow_spawning: bool = True,
        enable_progression_stats: bool = True,
        **kwargs,
    ):
        self.allow_passage_of_time = allow_passage_of_time
        self.allow_spawning = allow_spawning
        self.enable_progression_stats = enable_progression_stats
        super().__init__(
            name=name,
            resolution=resolution,
            max_episode_steps=max_episode_steps,
            **kwargs,
        )

    def create_observables(self) -> List[TranslationHandler]:
        obs: List[TranslationHandler] = [
            handlers.POVObservation(self.resolution),
            handlers.ObservationFromLifeStats(),
            handlers.ObservationFromCurrentLocation(),
        ]
        if self.enable_progression_stats:
            obs.extend(
                [
                    handlers.ObserveFromFullStats("mine_block"),
                    handlers.ObserveFromFullStats("pickup"),
                    handlers.ObserveFromFullStats("craft_item"),
                    handlers.ObserveFromFullStats("use_item"),
                    handlers.ObserveFromFullStats("damage_dealt"),
                    handlers.ObserveFromFullStats("kill_entity"),
                ]
            )
        return obs

    def create_rewardables(self) -> List[Handler]:
        return []

    def create_agent_handlers(self) -> List[Handler]:
        return []

    def create_server_world_generators(self) -> List[Handler]:
        return [handlers.DefaultWorldGenerator(force_reset=True)]

    def create_server_quit_producers(self) -> List[Handler]:
        return [handlers.ServerQuitWhenAnyAgentFinishes()]

    def create_server_decorators(self) -> List[Handler]:
        return []

    def create_server_initial_conditions(self) -> List[Handler]:
        return [
            handlers.TimeInitialCondition(
                allow_passage_of_time=self.allow_passage_of_time,
                start_time=6000,
            ),
            handlers.SpawningInitialCondition(allow_spawning=self.allow_spawning),
        ]

    def determine_success_from_rewards(self, rewards: list) -> bool:
        return True

    def is_from_folder(self, folder: str) -> bool:
        return False

    def get_docstring(self) -> str:
        return "Minecraft 1.16.5 exploration & self-progression environment (256x256 render -> 64x64 RGB obs)."


class ResizePOVWrapper(gym.Wrapper):
    """Center-crop widescreen frames to square and resize obs['pov'] to (obs_size, obs_size, 3) uint8.

    Preserves the full uncropped native frame in `last_raw_pov` (e.g., 1920x1080 for FHD clips)
    and provides a fast 256x256 square thumbnail for multi-world live preview.
    """

    def __init__(self, env: gym.Env, obs_size: int = 64, preview_size: int = 256):
        super().__init__(env)
        self.obs_size = int(obs_size)
        self.preview_size = int(preview_size)
        self.last_raw_pov: Optional[np.ndarray] = None
        self.last_preview_pov: Optional[np.ndarray] = None
        if isinstance(env.observation_space, gym.spaces.Dict):
            spaces = dict(env.observation_space.spaces)
            spaces["pov"] = gym.spaces.Box(
                low=0, high=255, shape=(self.obs_size, self.obs_size, 3), dtype=np.uint8
            )
            self.observation_space = gym.spaces.Dict(spaces)

    def _transform_obs(self, obs: dict) -> dict:
        raw = obs["pov"]
        self.last_raw_pov = raw
        h, w = raw.shape[:2]

        # Center-crop to square if rendered in 16:9 (e.g., 1920x1080) so AI 64x64 has zero aspect distortion
        if w != h:
            side = min(h, w)
            y0 = (h - side) // 2
            x0 = (w - side) // 2
            sq = raw[y0 : y0 + side, x0 : x0 + side]
        else:
            sq = raw

        if sq.shape[0] != self.preview_size or sq.shape[1] != self.preview_size:
            self.last_preview_pov = np.ascontiguousarray(
                cv2.resize(sq, (self.preview_size, self.preview_size), interpolation=cv2.INTER_AREA),
                dtype=np.uint8,
            )
        else:
            self.last_preview_pov = np.ascontiguousarray(sq, dtype=np.uint8)

        if sq.shape[0] != self.obs_size or sq.shape[1] != self.obs_size:
            pov = cv2.resize(sq, (self.obs_size, self.obs_size), interpolation=cv2.INTER_AREA)
        else:
            pov = sq

        out = dict(obs)
        out["pov"] = np.ascontiguousarray(pov, dtype=np.uint8)
        return out

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        return self._transform_obs(obs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self._transform_obs(obs), reward, done, info


class FrameStackWrapper(gym.Wrapper):
    """Appends obs['pov_stack'] with shape (stack_size, H, W, 3) uint8 for motion & mining-crack perception."""

    def __init__(self, env: gym.Env, stack_size: int = 4):
        super().__init__(env)
        self.stack_size = max(1, int(stack_size))
        self._frames: deque[np.ndarray] = deque(maxlen=self.stack_size)

    def _with_stack(self, obs: dict) -> dict:
        out = dict(obs)
        out["pov_stack"] = np.stack(list(self._frames), axis=0)
        return out

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        pov = obs["pov"]
        self._frames.clear()
        for _ in range(self.stack_size):
            self._frames.append(pov.copy())
        return self._with_stack(obs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self._frames.append(obs["pov"].copy())
        return self._with_stack(obs), reward, done, info


def register_exploration_env(
    env_id: str = PROGRESS_ENV_ID,
    render_resolution: Tuple[int, int] = (256, 256),
    max_episode_steps: Optional[int] = None,
    enable_progression_stats: Optional[bool] = None,
    gui_scale: Optional[float] = None,
) -> str:
    """Register the exploration/progression environment with Gym if not already registered."""
    if enable_progression_stats is None:
        enable_progression_stats = env_id != DEFAULT_ENV_ID
    if gui_scale is None:
        # Use comfortable Minecraft HUD scaling for HD/FHD recording windows
        gui_scale = 3.0 if render_resolution[0] >= 1280 else 1.0
    if env_id not in gym.envs.registry.env_specs:
        spec = Exploration64EnvSpec(
            name=env_id,
            resolution=render_resolution,
            max_episode_steps=max_episode_steps,
            enable_progression_stats=enable_progression_stats,
            guiscale_range=[gui_scale, gui_scale],
        )
        spec.register()
    return env_id


def make_exploration_env(
    env_id: str = PROGRESS_ENV_ID,
    obs_size: int = 64,
    render_resolution: Tuple[int, int] = (256, 256),
    max_episode_steps: Optional[int] = None,
    frame_stack: int = 1,
    gui_scale: Optional[float] = None,
) -> gym.Env:
    """Create a MineRL environment wrapped to output exact 64x64 RGB frames (and optional frame stack)."""
    if env_id in (DEFAULT_ENV_ID, PROGRESS_ENV_ID):
        gs = gui_scale if gui_scale is not None else (3.0 if render_resolution[0] >= 1280 else 1.0)
        spec_id = (
            env_id
            if (render_resolution == (256, 256) and gs == 1.0)
            else f"{env_id.split('-v')[0]}_{render_resolution[0]}x{render_resolution[1]}_g{int(gs)}-v0"
        )
        register_exploration_env(
            env_id=spec_id,
            render_resolution=render_resolution,
            max_episode_steps=max_episode_steps,
            enable_progression_stats=(env_id != DEFAULT_ENV_ID),
            gui_scale=gs,
        )
        env_id = spec_id
    env: gym.Env = gym.make(env_id)
    env = ResizePOVWrapper(env, obs_size=obs_size)
    if frame_stack > 1:
        env = FrameStackWrapper(env, stack_size=frame_stack)
    return env
