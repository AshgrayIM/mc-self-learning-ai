"""Lightweight Minecraft 1.16.5 exploration environment with 256x256 GLFW-safe rendering and 64x64 RGB output."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import gym
import minerl.herobraine.hero.handlers as handlers
import numpy as np
from minerl.herobraine.env_specs.human_controls import HumanControlEnvSpec
from minerl.herobraine.hero.handler import Handler
from minerl.herobraine.hero.handlers.translation import TranslationHandler

DEFAULT_ENV_ID = "MineRLExplore64-v0"


class Exploration64EnvSpec(HumanControlEnvSpec):
    """Lightweight survival/exploration spec compatible with MineRL 1.0.2 (MC 1.16.5).

    Windows GLFW enforces a minimum window width (~136px), so we render at 256x256
    and downsample cleanly to 64x64 in ResizePOVWrapper without aspect-ratio distortion.
    """

    def __init__(
        self,
        name: str = DEFAULT_ENV_ID,
        resolution: Tuple[int, int] = (256, 256),
        max_episode_steps: int = 1000,
        allow_passage_of_time: bool = False,
        allow_spawning: bool = False,
        **kwargs,
    ):
        self.allow_passage_of_time = allow_passage_of_time
        self.allow_spawning = allow_spawning
        super().__init__(
            name=name,
            resolution=resolution,
            max_episode_steps=max_episode_steps,
            **kwargs,
        )

    def create_observables(self) -> List[TranslationHandler]:
        return [
            handlers.POVObservation(self.resolution),
            handlers.ObservationFromLifeStats(),
            handlers.ObservationFromCurrentLocation(),
        ]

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
        return "Lightweight Minecraft 1.16.5 exploration environment (256x256 render -> 64x64 RGB obs)."


class ResizePOVWrapper(gym.Wrapper):
    """Resize obs['pov'] to (obs_size, obs_size, 3) uint8 while preserving raw_pov for optional visualization."""

    def __init__(self, env: gym.Env, obs_size: int = 64):
        super().__init__(env)
        self.obs_size = int(obs_size)
        self.last_raw_pov: np.ndarray | None = None
        if isinstance(env.observation_space, gym.spaces.Dict):
            spaces = dict(env.observation_space.spaces)
            spaces["pov"] = gym.spaces.Box(
                low=0, high=255, shape=(self.obs_size, self.obs_size, 3), dtype=np.uint8
            )
            self.observation_space = gym.spaces.Dict(spaces)

    def _transform_obs(self, obs: dict) -> dict:
        pov = obs["pov"]
        self.last_raw_pov = pov
        if pov.shape[0] != self.obs_size or pov.shape[1] != self.obs_size:
            pov = cv2.resize(pov, (self.obs_size, self.obs_size), interpolation=cv2.INTER_AREA)
        out = dict(obs)
        out["pov"] = np.ascontiguousarray(pov, dtype=np.uint8)
        return out

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        return self._transform_obs(obs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self._transform_obs(obs), reward, done, info


def register_exploration_env(
    env_id: str = DEFAULT_ENV_ID,
    render_resolution: Tuple[int, int] = (256, 256),
    max_episode_steps: int = 1000,
) -> str:
    """Register the exploration environment with Gym if not already registered."""
    if env_id not in gym.envs.registry.env_specs:
        spec = Exploration64EnvSpec(
            name=env_id,
            resolution=render_resolution,
            max_episode_steps=max_episode_steps,
        )
        spec.register()
    return env_id


def make_exploration_env(
    env_id: str = DEFAULT_ENV_ID,
    obs_size: int = 64,
    render_resolution: Tuple[int, int] = (256, 256),
    max_episode_steps: int = 1000,
) -> gym.Env:
    """Create a MineRL environment wrapped to output exact (obs_size, obs_size, 3) RGB frames."""
    if env_id == DEFAULT_ENV_ID:
        register_exploration_env(
            env_id=env_id,
            render_resolution=render_resolution,
            max_episode_steps=max_episode_steps,
        )
    env = gym.make(env_id)
    return ResizePOVWrapper(env, obs_size=obs_size)
