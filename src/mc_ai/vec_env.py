"""Vectorized continuous-world Minecraft runner with Worker-0 native FHD 60fps highlight recording & N-way live thumbnails."""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np


@dataclass
class VecStepResult:
    obs_stacks: np.ndarray                 # (N, S, 64, 64, 3) uint8
    povs: np.ndarray                       # (N, 64, 64, 3) uint8
    preview_povs: Optional[np.ndarray]     # (N, 256, 256, 3) uint8 for 2x2 live multiview
    extrinsic_rewards: List[float]
    progression_rewards: List[float]
    dones: List[bool]
    infos: List[Dict[str, Any]]


def _build_worker_env(cfg: Dict[str, Any], worker_idx: int):
    project_root = Path(__file__).resolve().parent.parent.parent
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import minerl  # noqa: F401
    from mc_ai.action_space import DiscreteExplorationWrapper
    from mc_ai.env_spec import PROGRESS_ENV_ID, make_exploration_env
    from mc_ai.progression import ProgressionRewardTracker

    # Worker 0 renders at native FHD (1920x1080) for clean 60fps achievement clips;
    # Workers 1..N render at fast 256x256 for high-speed parallel experience collection.
    if worker_idx == 0 and bool(cfg.get("enable_fhd_clips", True)):
        render_res = (int(cfg.get("w0_clip_width", 1920)), int(cfg.get("w0_clip_height", 1080)))
        gui_scale = float(cfg.get("w0_gui_scale", 3.0))
    else:
        rs = int(cfg.get("render_size", 256))
        render_res = (rs, rs)
        gui_scale = 1.0

    base_env = make_exploration_env(
        env_id=str(cfg.get("env_id", PROGRESS_ENV_ID)),
        obs_size=int(cfg.get("obs_size", 64)),
        render_resolution=render_res,
        max_episode_steps=None,  # Continuous world: never force-reset by timer
        frame_stack=int(cfg.get("frame_stack", 4)),
        gui_scale=gui_scale,
    )
    env = DiscreteExplorationWrapper(
        base_env,
        action_repeat=int(cfg.get("action_repeat", 4)),
        pitch_min=float(cfg.get("pitch_min", -35.0)),
        pitch_max=float(cfg.get("pitch_max", 45.0)),
    )
    tracker = ProgressionRewardTracker()
    return base_env, env, tracker, render_res


def _get_resize_wrapper(env):
    cur = env
    while cur is not None:
        if hasattr(cur, "last_raw_pov"):
            return cur
        cur = getattr(cur, "env", None)
    return None


def _make_w0_recorder(cfg: Dict[str, Any], recorded_highlights: Set[str]):
    from mc_ai.highlight_recorder import AchievementHighlightRecorder

    project_root = Path(__file__).resolve().parent.parent.parent
    run_name = str(cfg.get("run_name", "mc_progress_v2"))
    out_dir = project_root / "videos" / run_name / "achievements"
    return AchievementHighlightRecorder(
        output_dir=out_dir,
        target_resolution=(int(cfg.get("w0_clip_width", 1920)), int(cfg.get("w0_clip_height", 1080))),
        source_tick_fps=20,
        output_fps=int(cfg.get("highlight_fps", 60)),
        pre_ticks=int(cfg.get("highlight_pre_ticks", 160)),
        post_ticks=int(cfg.get("highlight_post_ticks", 120)),
        recorded_achievements=recorded_highlights,
    )


def _worker_main(
    conn,
    cfg: Dict[str, Any],
    worker_idx: int,
    send_preview: bool,
    recorded_highlights: Set[str],
) -> None:
    import traceback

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
    recorder = None
    try:
        t0 = time.time()
        base_env, env, tracker, render_res = _build_worker_env(cfg, worker_idx)
        print(
            f"  [Worker {worker_idx}] Launching isolated Minecraft ({render_res[0]}x{render_res[1]})...",
            flush=True,
        )
        resize_wrapper = _get_resize_wrapper(base_env)
        max_life_steps = int(cfg.get("max_life_steps", 0))
        life_steps = 0

        if worker_idx == 0 and bool(cfg.get("enable_fhd_clips", True)):
            from mc_ai.clip_triggers import YouTubeClipTriggerEngine

            recorder = _make_w0_recorder(cfg, recorded_highlights)
            clip_engine = YouTubeClipTriggerEngine(already_recorded=recorded_highlights)
        else:
            clip_engine = None

        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                obs = env.reset()
                tracker.reset(obs)
                if clip_engine is not None:
                    clip_engine.reset_life(obs)
                life_steps = 0
                if recorder is not None and resize_wrapper is not None:
                    recorder.push_tick_frame(resize_wrapper.last_raw_pov)
                raw_shape = resize_wrapper.last_raw_pov.shape if (resize_wrapper and resize_wrapper.last_raw_pov is not None) else None
                print(
                    f"  [Worker {worker_idx}] Ready! ({time.time() - t0:.1f}s, native={raw_shape})",
                    flush=True,
                )
                preview = resize_wrapper.last_preview_pov if (send_preview and resize_wrapper is not None) else None
                conn.send(
                    (
                        "ok",
                        (
                            obs["pov_stack"],
                            obs["pov"],
                            preview,
                            {"pitch": float(obs.get("location_stats", {}).get("pitch", 0.0))},
                        ),
                    )
                )
            elif cmd == "step":
                action, global_step = data

                def _on_tick(tick_obs: dict, act_name: str) -> None:
                    if recorder is not None and resize_wrapper is not None:
                        recorder.push_tick_frame(resize_wrapper.last_raw_pov)

                next_obs, ext_r, env_done, info = env.step(int(action), on_tick=_on_tick if recorder is not None else None)
                life_steps += 1
                prog = tracker.step(next_obs)
                done = bool(env_done or (max_life_steps > 0 and life_steps >= max_life_steps))

                triggered_clips: List[str] = []
                triggered_clip_keys: List[str] = []
                if recorder is not None and clip_engine is not None:
                    clip_events = clip_engine.evaluate(next_obs, prog, done=done, global_step=global_step)
                    life_val = float(next_obs.get("life_stats", {}).get("life", 20.0))
                    loc = next_obs.get("location_stats", {})
                    meta = {
                        "hp": round(life_val, 1),
                        "x": round(float(loc.get("xpos", 0.0)), 1),
                        "z": round(float(loc.get("zpos", 0.0)), 1),
                        "blocks_mined": int(prog["blocks_mined"]),
                        "items_picked": int(prog["items_picked"]),
                        "max_displacement": round(float(prog["max_displacement"]), 1),
                    }
                    for ev in clip_events:
                        post_override = 20 if ev.category == "death" else None
                        if recorder.trigger(
                            ev.key,
                            global_step,
                            category=ev.category,
                            label=ev.label,
                            post_ticks_override=post_override,
                            metadata=meta,
                        ):
                            triggered_clips.append(f"{ev.category}:{ev.label}")
                            triggered_clip_keys.append(ev.key)

                life_stats = next_obs.get("life_stats", {}) if isinstance(next_obs.get("life_stats"), dict) else {}
                info_out: Dict[str, Any] = {
                    "action_name": info.get("action_name", "-"),
                    "pitch": float(info.get("pitch", 0.0)),
                    "hp": float(life_stats.get("life", 20.0)),
                    "food": float(life_stats.get("food", 20.0)),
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
                    "triggered_clips": triggered_clips,
                    "triggered_clip_keys": triggered_clip_keys,
                    "is_recording_clip": recorder.is_recording if recorder is not None else False,
                    "clips_saved_count": len(recorder.saved_files) if recorder is not None else 0,
                    "terminal_obs_stack": next_obs["pov_stack"],
                }

                preview = resize_wrapper.last_preview_pov if (send_preview and resize_wrapper is not None) else None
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
                    if clip_engine is not None:
                        clip_engine.reset_life(reset_obs)
                    life_steps = 0
                    obs_stack_out = reset_obs["pov_stack"]
                    pov_out = reset_obs["pov"]
                    if send_preview and resize_wrapper is not None:
                        preview = resize_wrapper.last_preview_pov

                conn.send(
                    (
                        "ok",
                        (obs_stack_out, pov_out, preview, float(ext_r), float(prog["progression_reward"]), done, info_out),
                    )
                )
            elif cmd == "close":
                if recorder is not None:
                    saved = recorder.flush()
                    conn.send(("ok", saved))
                else:
                    conn.send(("ok", []))
                break
    except KeyboardInterrupt:
        if recorder is not None:
            recorder.flush()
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
    """In-process VecEnv wrapper for num_envs=1 with native FHD 60fps clip recorder."""

    def __init__(self, cfg: Dict[str, Any], send_preview: bool = True, recorded_highlights: Optional[Set[str]] = None):
        self.num_envs = 1
        self.cfg = cfg
        self.send_preview = send_preview
        self.base_env, self.env, self.tracker, self.render_res = _build_worker_env(cfg, worker_idx=0)
        self.resize_wrapper = _get_resize_wrapper(self.base_env)
        self.action_space = self.env.action_space
        self.max_life_steps = int(cfg.get("max_life_steps", 0))
        self.life_steps = 0
        if bool(cfg.get("enable_fhd_clips", True)):
            from mc_ai.clip_triggers import YouTubeClipTriggerEngine

            rec_init = set(recorded_highlights or set())
            self.recorder = _make_w0_recorder(cfg, rec_init)
            self.clip_engine = YouTubeClipTriggerEngine(already_recorded=rec_init)
        else:
            self.recorder = None
            self.clip_engine = None

    def reset(self) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        obs = self.env.reset()
        self.tracker.reset(obs)
        if self.clip_engine is not None:
            self.clip_engine.reset_life(obs)
        self.life_steps = 0
        if self.recorder is not None and self.resize_wrapper is not None:
            self.recorder.push_tick_frame(self.resize_wrapper.last_raw_pov)
        preview = (
            self.resize_wrapper.last_preview_pov[None, ...]
            if (self.send_preview and self.resize_wrapper is not None and self.resize_wrapper.last_preview_pov is not None)
            else None
        )
        return obs["pov_stack"][None, ...], obs["pov"][None, ...], preview

    def step(self, actions: List[int], global_step: int = 0, on_tick=None) -> VecStepResult:
        def _combined_tick(tick_obs: dict, act_name: str) -> None:
            if self.recorder is not None and self.resize_wrapper is not None:
                self.recorder.push_tick_frame(self.resize_wrapper.last_raw_pov)
            if on_tick is not None:
                on_tick(tick_obs, act_name)

        next_obs, ext_r, env_done, info = self.env.step(int(actions[0]), on_tick=_combined_tick)
        self.life_steps += 1
        prog = self.tracker.step(next_obs)
        done = bool(env_done or (self.max_life_steps > 0 and self.life_steps >= self.max_life_steps))

        triggered_clips: List[str] = []
        triggered_clip_keys: List[str] = []
        if self.recorder is not None and self.clip_engine is not None:
            clip_events = self.clip_engine.evaluate(next_obs, prog, done=done, global_step=global_step)
            life_val = float(next_obs.get("life_stats", {}).get("life", 20.0))
            loc = next_obs.get("location_stats", {})
            meta = {
                "hp": round(life_val, 1),
                "x": round(float(loc.get("xpos", 0.0)), 1),
                "z": round(float(loc.get("zpos", 0.0)), 1),
                "blocks_mined": int(prog["blocks_mined"]),
                "items_picked": int(prog["items_picked"]),
                "max_displacement": round(float(prog["max_displacement"]), 1),
            }
            for ev in clip_events:
                post_override = 20 if ev.category == "death" else None
                if self.recorder.trigger(
                    ev.key,
                    global_step,
                    category=ev.category,
                    label=ev.label,
                    post_ticks_override=post_override,
                    metadata=meta,
                ):
                    triggered_clips.append(f"{ev.category}:{ev.label}")
                    triggered_clip_keys.append(ev.key)

        life_stats = next_obs.get("life_stats", {}) if isinstance(next_obs.get("life_stats"), dict) else {}
        info_out: Dict[str, Any] = {
            "action_name": info.get("action_name", "-"),
            "pitch": float(info.get("pitch", 0.0)),
            "hp": float(life_stats.get("life", 20.0)),
            "food": float(life_stats.get("food", 20.0)),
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
            "triggered_clips": triggered_clips,
            "triggered_clip_keys": triggered_clip_keys,
            "is_recording_clip": self.recorder.is_recording if self.recorder is not None else False,
            "clips_saved_count": len(self.recorder.saved_files) if self.recorder is not None else 0,
            "terminal_obs_stack": next_obs["pov_stack"],
        }

        preview = (
            self.resize_wrapper.last_preview_pov[None, ...]
            if (self.send_preview and self.resize_wrapper is not None and self.resize_wrapper.last_preview_pov is not None)
            else None
        )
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
            if self.clip_engine is not None:
                self.clip_engine.reset_life(reset_obs)
            self.life_steps = 0
            obs_stack_out = reset_obs["pov_stack"]
            pov_out = reset_obs["pov"]
            if self.send_preview and self.resize_wrapper is not None and self.resize_wrapper.last_preview_pov is not None:
                preview = self.resize_wrapper.last_preview_pov[None, ...]

        return VecStepResult(
            obs_stacks=obs_stack_out[None, ...],
            povs=pov_out[None, ...],
            preview_povs=preview,
            extrinsic_rewards=[float(ext_r)],
            progression_rewards=[float(prog["progression_reward"])],
            dones=[done],
            infos=[info_out],
        )

    def close(self) -> List[str]:
        saved: List[str] = []
        if self.recorder is not None:
            saved = self.recorder.flush()
        self.env.close()
        return saved


class SubprocMinecraftVecEnv:
    """Runs N isolated continuous MineRL worlds in parallel (Worker 0 renders native FHD for clips)."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        num_envs: int,
        send_preview: bool = True,
        recorded_highlights: Optional[Set[str]] = None,
    ):
        import gym
        from mc_ai.action_space import EXPLORATION_ACTIONS

        self.num_envs = int(num_envs)
        self.cfg = cfg
        self.send_preview = send_preview
        self.action_space = gym.spaces.Discrete(len(EXPLORATION_ACTIONS))
        ctx = mp.get_context("spawn")
        self._parents = []
        self._procs = []

        rec_set = set(recorded_highlights or set())
        for idx in range(self.num_envs):
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_main,
                args=(child_conn, cfg, idx, send_preview, rec_set if idx == 0 else set()),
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
        previews = np.stack([r[2] for r in results], axis=0) if (self.send_preview and results[0][2] is not None) else None
        return obs_stacks, povs, previews

    def step(self, actions: List[int], global_step: int = 0, on_tick=None) -> VecStepResult:
        for conn, act in zip(self._parents, actions):
            conn.send(("step", (int(act), int(global_step))))
        results = [self._recv_checked(conn, i) for i, conn in enumerate(self._parents)]
        obs_stacks = np.stack([r[0] for r in results], axis=0)
        povs = np.stack([r[1] for r in results], axis=0)
        previews = np.stack([r[2] for r in results], axis=0) if (self.send_preview and results[0][2] is not None) else None
        ext_rewards = [r[3] for r in results]
        prog_rewards = [r[4] for r in results]
        dones = [r[5] for r in results]
        infos = [r[6] for r in results]
        return VecStepResult(
            obs_stacks=obs_stacks,
            povs=povs,
            preview_povs=previews,
            extrinsic_rewards=ext_rewards,
            progression_rewards=prog_rewards,
            dones=dones,
            infos=infos,
        )

    def close(self) -> List[str]:
        saved_all: List[str] = []
        for idx, conn in enumerate(self._parents):
            try:
                conn.send(("close", None))
            except Exception:
                pass
        for idx, conn in enumerate(self._parents):
            try:
                if conn.poll(timeout=60):
                    status, payload = conn.recv()
                    if status == "ok" and isinstance(payload, list):
                        saved_all.extend(payload)
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=20)
            if proc.is_alive():
                proc.terminate()
        for conn in self._parents:
            try:
                conn.close()
            except Exception:
                pass
        return saved_all


def make_vec_env(
    cfg: Dict[str, Any],
    num_envs: int = 1,
    send_preview: bool = True,
    recorded_highlights: Optional[Set[str]] = None,
):
    if int(num_envs) <= 1:
        return SingleMinecraftVecEnv(cfg, send_preview=send_preview, recorded_highlights=recorded_highlights)
    return SubprocMinecraftVecEnv(
        cfg,
        num_envs=int(num_envs),
        send_preview=send_preview,
        recorded_highlights=recorded_highlights,
    )
