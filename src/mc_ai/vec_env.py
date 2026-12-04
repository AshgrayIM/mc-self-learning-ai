"""Vectorized Minecraft environment runner (single-process or multi-process parallel MineRL instances)."""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class VecStepResult:
    obs_stacks: np.ndarray            # (N, S, 64, 64, 3) uint8
    povs: np.ndarray                  # (N, 64, 64, 3) uint8
    extrinsic_rewards: List[float]
    progression_rewards: List[float]
    dones: List[bool]
    infos: List[Dict[str, Any]]
    worker0_raw_pov: Optional[np.ndarray]


def _build_worker_env(cfg: Dict[str, Any], worker_idx: int):
    project_root = Path(__file__).resolve().parent.parent.parent
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import minerl  # noqa: F401
    from mc_ai.action_space import DiscreteExplorationWrapper
    from mc_ai.env_spec import PROGRESS_ENV_ID, make_exploration_env
    from mc_ai.progression import ProgressionRewardTracker

    base_env = make_exploration_env(
        env_id=str(cfg.get("env_id", PROGRESS_ENV_ID)),
        obs_size=int(cfg.get("obs_size", 64)),
        render_resolution=(int(cfg.get("render_size", 256)), int(cfg.get("render_size", 256))),
        max_episode_steps=None,  # Continuous world: never force-reset by step limit
        frame_stack=int(cfg.get("frame_stack", 4)),
    )
    env = DiscreteExplorationWrapper(
        base_env,
        action_repeat=int(cfg.get("action_repeat", 4)),
        pitch_min=float(cfg.get("pitch_min", -35.0)),
        pitch_max=float(cfg.get("pitch_max", 45.0)),
    )
    tracker = ProgressionRewardTracker()
    return base_env, env, tracker


def _get_resize_wrapper(env):
    cur = env
    while cur is not None:
        if hasattr(cur, "last_raw_pov"):
            return cur
        cur = getattr(cur, "env", None)
    return None


def _worker_main(conn, cfg: Dict[str, Any], worker_idx: int, send_raw_pov: bool) -> None:
    import traceback

    # Isolate each Minecraft JVM in C:\workspace\...\mc_cache\tmp_instances (avoids filling Z:\Temp)
    project_root = Path(__file__).resolve().parent.parent.parent
    tmp_root = project_root / "mc_cache" / "tmp_instances"
    tmp_root.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(tmp_root)
    os.environ["TMP"] = str(tmp_root)
    os.environ["MINERL_TMP_INSTANCES"] = "1"

    stagger_sec = float(cfg.get("worker_stagger_sec", 2.0))
    if worker_idx > 0 and stagger_sec > 0:
        time.sleep(worker_idx * stagger_sec)

    env = None
    try:
        print(f"  [Worker {worker_idx}] Launching isolated Minecraft instance...", flush=True)
        t0 = time.time()
        base_env, env, tracker = _build_worker_env(cfg, worker_idx)
        resize_wrapper = _get_resize_wrapper(base_env)
        max_life_steps = int(cfg.get("max_life_steps", 0))  # 0 = infinite continuous world (reset only on death)
        life_steps = 0

        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                obs = env.reset()
                tracker.reset(obs)
                life_steps = 0
                raw_pov = resize_wrapper.last_raw_pov if (send_raw_pov and resize_wrapper is not None) else None
                print(f"  [Worker {worker_idx}] Ready! ({time.time() - t0:.1f}s)", flush=True)
                conn.send(
                    (
                        "ok",
                        (
                            obs["pov_stack"],
                            obs["pov"],
                            raw_pov,
                            {"pitch": float(obs.get("location_stats", {}).get("pitch", 0.0))},
                        ),
                    )
                )
            elif cmd == "step":
                action = int(data)
                next_obs, ext_r, env_done, info = env.step(action)
                life_steps += 1
                prog = tracker.step(next_obs)
                done = bool(env_done or (max_life_steps > 0 and life_steps >= max_life_steps))

                info_out: Dict[str, Any] = {
                    "action_name": info.get("action_name", "-"),
                    "pitch": float(info.get("pitch", 0.0)),
                    "life_steps": life_steps,
                    "blocks_mined": prog["blocks_mined"],
                    "items_picked": prog["items_picked"],
                    "items_crafted": prog["items_crafted"],
                    "unique_discoveries": prog["unique_discoveries"],
                    "visited_cells": prog["visited_cells"],
                    "max_displacement": prog["max_displacement"],
                    "spatial_reward": prog["spatial_reward"],
                    "discovery_reward": prog["discovery_reward"],
                    "newly_discovered": prog["newly_discovered"],
                    "terminal_obs_stack": next_obs["pov_stack"],
                }

                raw_pov = resize_wrapper.last_raw_pov if (send_raw_pov and resize_wrapper is not None) else None
                pov_out = next_obs["pov"]
                obs_stack_out = next_obs["pov_stack"]

                if done:
                    info_out["death_summary"] = {
                        "worker_idx": worker_idx,
                        "survival_steps": life_steps,
                        "max_displacement": prog["max_displacement"],
                        "visited_cells": prog["visited_cells"],
                        "blocks_mined": prog["blocks_mined"],
                        "items_picked": prog["items_picked"],
                        "items_crafted": prog["items_crafted"],
                        "unique_discoveries": prog["unique_discoveries"],
                    }
                    reset_obs = env.reset()
                    tracker.reset(reset_obs)
                    life_steps = 0
                    obs_stack_out = reset_obs["pov_stack"]
                    pov_out = reset_obs["pov"]
                    if send_raw_pov and resize_wrapper is not None:
                        raw_pov = resize_wrapper.last_raw_pov

                conn.send(
                    (
                        "ok",
                        (obs_stack_out, pov_out, float(ext_r), float(prog["progression_reward"]), done, info_out, raw_pov),
                    )
                )
            elif cmd == "close":
                break
    except KeyboardInterrupt:
        pass
    except Exception:
        tb = traceback.format_exc()
        print(f"  [Worker {worker_idx}] ERROR:\n{tb}", flush=True)
        try:
            conn.send(("err", tb))
        except Exception:
            pass
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


class SingleMinecraftVecEnv:
    """In-process VecEnv wrapper for num_envs=1 (supports per-tick live callbacks with zero IPC overhead)."""

    def __init__(self, cfg: Dict[str, Any]):
        self.num_envs = 1
        self.cfg = cfg
        self.base_env, self.env, self.tracker = _build_worker_env(cfg, worker_idx=0)
        self.resize_wrapper = _get_resize_wrapper(self.base_env)
        self.action_space = self.env.action_space
        self.max_life_steps = int(cfg.get("max_life_steps", 0))
        self.life_steps = 0

    def reset(self) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        obs = self.env.reset()
        self.tracker.reset(obs)
        self.life_steps = 0
        raw_pov = self.resize_wrapper.last_raw_pov if self.resize_wrapper is not None else None
        return obs["pov_stack"][None, ...], obs["pov"][None, ...], raw_pov

    def step(self, actions: List[int], on_tick=None) -> VecStepResult:
        next_obs, ext_r, env_done, info = self.env.step(int(actions[0]), on_tick=on_tick)
        self.life_steps += 1
        prog = self.tracker.step(next_obs)
        done = bool(env_done or (self.max_life_steps > 0 and self.life_steps >= self.max_life_steps))

        info_out: Dict[str, Any] = {
            "action_name": info.get("action_name", "-"),
            "pitch": float(info.get("pitch", 0.0)),
            "life_steps": self.life_steps,
            "blocks_mined": prog["blocks_mined"],
            "items_picked": prog["items_picked"],
            "items_crafted": prog["items_crafted"],
            "unique_discoveries": prog["unique_discoveries"],
            "visited_cells": prog["visited_cells"],
            "max_displacement": prog["max_displacement"],
            "spatial_reward": prog["spatial_reward"],
            "discovery_reward": prog["discovery_reward"],
            "newly_discovered": prog["newly_discovered"],
            "terminal_obs_stack": next_obs["pov_stack"],
        }

        raw_pov = self.resize_wrapper.last_raw_pov if self.resize_wrapper is not None else None
        obs_stack_out = next_obs["pov_stack"]
        pov_out = next_obs["pov"]

        if done:
            info_out["death_summary"] = {
                "worker_idx": 0,
                "survival_steps": self.life_steps,
                "max_displacement": prog["max_displacement"],
                "visited_cells": prog["visited_cells"],
                "blocks_mined": prog["blocks_mined"],
                "items_picked": prog["items_picked"],
                "items_crafted": prog["items_crafted"],
                "unique_discoveries": prog["unique_discoveries"],
            }
            reset_obs = self.env.reset()
            self.tracker.reset(reset_obs)
            self.life_steps = 0
            obs_stack_out = reset_obs["pov_stack"]
            pov_out = reset_obs["pov"]
            if self.resize_wrapper is not None:
                raw_pov = self.resize_wrapper.last_raw_pov

        return VecStepResult(
            obs_stacks=obs_stack_out[None, ...],
            povs=pov_out[None, ...],
            extrinsic_rewards=[float(ext_r)],
            progression_rewards=[float(prog["progression_reward"])],
            dones=[done],
            infos=[info_out],
            worker0_raw_pov=raw_pov,
        )

    def close(self) -> None:
        self.env.close()


class SubprocMinecraftVecEnv:
    """Runs N isolated MineRL 1.0.2 instances in parallel using Windows spawn multiprocessing."""

    def __init__(self, cfg: Dict[str, Any], num_envs: int, capture_worker0_raw: bool = True):
        from mc_ai.action_space import EXPLORATION_ACTIONS
        import gym

        self.num_envs = int(num_envs)
        self.cfg = cfg
        self.action_space = gym.spaces.Discrete(len(EXPLORATION_ACTIONS))
        ctx = mp.get_context("spawn")
        self._parents = []
        self._procs = []

        for idx in range(self.num_envs):
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_main,
                args=(child_conn, cfg, idx, capture_worker0_raw and idx == 0),
                daemon=False,
            )
            proc.start()
            child_conn.close()
            self._parents.append(parent_conn)
            self._procs.append(proc)

    @staticmethod
    def _recv_checked(conn, worker_idx: int):
        status, payload = conn.recv()
        if status == "err":
            raise RuntimeError(f"Worker {worker_idx} failed:\n{payload}")
        return payload

    def reset(self) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        for conn in self._parents:
            conn.send(("reset", None))
        results = [self._recv_checked(conn, i) for i, conn in enumerate(self._parents)]
        obs_stacks = np.stack([r[0] for r in results], axis=0)
        povs = np.stack([r[1] for r in results], axis=0)
        worker0_raw = results[0][2]
        return obs_stacks, povs, worker0_raw

    def step(self, actions: List[int], on_tick=None) -> VecStepResult:
        for conn, act in zip(self._parents, actions):
            conn.send(("step", int(act)))
        results = [self._recv_checked(conn, i) for i, conn in enumerate(self._parents)]
        obs_stacks = np.stack([r[0] for r in results], axis=0)
        povs = np.stack([r[1] for r in results], axis=0)
        ext_rewards = [r[2] for r in results]
        prog_rewards = [r[3] for r in results]
        dones = [r[4] for r in results]
        infos = [r[5] for r in results]
        worker0_raw = results[0][6]
        return VecStepResult(
            obs_stacks=obs_stacks,
            povs=povs,
            extrinsic_rewards=ext_rewards,
            progression_rewards=prog_rewards,
            dones=dones,
            infos=infos,
            worker0_raw_pov=worker0_raw,
        )

    def close(self) -> None:
        for conn in self._parents:
            try:
                conn.send(("close", None))
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=15)
            if proc.is_alive():
                proc.terminate()
        for conn in self._parents:
            try:
                conn.close()
            except Exception:
                pass


def make_vec_env(cfg: Dict[str, Any], num_envs: int = 1, capture_worker0_raw: bool = True):
    if int(num_envs) <= 1:
        return SingleMinecraftVecEnv(cfg)
    return SubprocMinecraftVecEnv(cfg, num_envs=int(num_envs), capture_worker0_raw=capture_worker0_raw)
