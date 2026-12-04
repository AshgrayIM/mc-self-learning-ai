"""Spectator / Showcase Mode: Load a saved checkpoint and watch the trained AI play in real-time (1x speed, FHD)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import minerl  # noqa: E402, F401
from mc_ai.action_space import DiscreteExplorationWrapper, EXPLORATION_ACTIONS  # noqa: E402
from mc_ai.agent import AgentConfig, SelfLearningAgent  # noqa: E402
from mc_ai.env_spec import PROGRESS_ENV_ID, make_exploration_env  # noqa: E402
from mc_ai.progression import ProgressionRewardTracker  # noqa: E402


def load_yaml_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_resize_wrapper(env):
    cur = env
    while cur is not None:
        if hasattr(cur, "last_raw_pov"):
            return cur
        cur = getattr(cur, "env", None)
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch a trained Minecraft AI checkpoint play in real-time")
    parser.add_argument("--config", default="configs/default.yaml", help="Config file path")
    parser.add_argument("--run-name", default=None, help="Run name to auto-locate checkpoints/<run_name>/latest.pt")
    parser.add_argument("--checkpoint", default=None, help="Explicit .pt checkpoint path (overrides --run-name)")
    parser.add_argument("--steps", type=int, default=0, help="Max decision steps (0 = infinite until Ctrl+C)")
    parser.add_argument("--eps", type=float, default=0.03, help="Tiny evaluation epsilon to avoid getting stuck (0.0 = pure greedy)")
    parser.add_argument("--width", type=int, default=1920, help="Minecraft window width (default 1920)")
    parser.add_argument("--height", type=int, default=1080, help="Minecraft window height (default 1080)")
    parser.add_argument("--gui-scale", type=float, default=3.0, help="Minecraft in-game HUD scale")
    parser.add_argument("--no-realtime", action="store_true", help="Disable 1x real-time pacing (run as fast as possible)")
    parser.add_argument("--record", default=None, help="Optional output MP4 path (1080p 60fps clean gameplay)")
    parser.add_argument("--seed", type=int, default=100, help="Random seed")
    return parser.parse_args()


def watch(args: argparse.Namespace) -> None:
    cfg = load_yaml_config(Path(args.config))
    run_name = args.run_name or str(cfg.get("run_name", "mc_progress_v2"))
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (PROJECT_ROOT / "checkpoints" / run_name / "latest.pt")

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            f"Run training first (e.g., .\\run_train_live.bat) or pass --checkpoint <path_to_pt>."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved_cfg = payload.get("config", {})

    agent_cfg = AgentConfig(
        num_actions=int(saved_cfg.get("num_actions", len(EXPLORATION_ACTIONS))),
        frame_stack=int(saved_cfg.get("frame_stack", 4)),
        feature_dim=int(saved_cfg.get("feature_dim", 512)),
        hidden_dim=int(saved_cfg.get("hidden_dim", 512)),
        short_term_capacity=128,
        long_term_capacity=128,
        use_amp=bool(saved_cfg.get("use_amp", True)),
        seed=args.seed,
    )
    agent = SelfLearningAgent(agent_cfg, device=device)
    agent.load_checkpoint(ckpt_path)
    agent.q_net.eval()
    agent.icm.eval()

    print("=== Minecraft AI Spectator / Showcase Mode ===")
    print(f"Checkpoint:   {ckpt_path}")
    print(
        f"Trained Info: total_steps={agent.total_steps:,} | sleep_cycles={agent.sleep_cycles} | "
        f"achievements={len(agent.unlocked_achievements)}"
    )
    print(
        f"Display:      {args.width}x{args.height} (GuiScale={args.gui_scale}) | "
        f"Realtime 1x: {not args.no_realtime} | Eval eps: {args.eps}"
    )
    if args.record:
        print(f"Recording:    {args.record} (FHD 60fps)")
    print("Press Ctrl+C in this terminal to stop watching.\n", flush=True)

    base_env = make_exploration_env(
        env_id=str(cfg.get("env_id", PROGRESS_ENV_ID)),
        obs_size=int(cfg.get("obs_size", 64)),
        render_resolution=(args.width, args.height),
        max_episode_steps=None,
        frame_stack=agent_cfg.frame_stack,
        gui_scale=args.gui_scale,
    )
    resize_wrapper = get_resize_wrapper(base_env)
    env = DiscreteExplorationWrapper(
        base_env,
        action_repeat=int(cfg.get("action_repeat", 4)),
        pitch_min=float(cfg.get("pitch_min", -35.0)),
        pitch_max=float(cfg.get("pitch_max", 45.0)),
    )
    tracker = ProgressionRewardTracker()

    writer = None
    if args.record:
        out_path = Path(args.record)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(
            str(out_path),
            fps=60,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=8,
            ffmpeg_params=["-crf", "18", "-preset", "fast", "-movflags", "+faststart"],
        )

    tick_interval = 0.05  # 20 Minecraft ticks/sec = 1x real-time speed
    last_tick_time = time.perf_counter()

    def _on_tick(tick_obs: dict, act_name: str) -> None:
        nonlocal last_tick_time
        if writer is not None and resize_wrapper is not None and resize_wrapper.last_raw_pov is not None:
            raw = resize_wrapper.last_raw_pov
            if raw.shape[1] != args.width or raw.shape[0] != args.height:
                raw = cv2.resize(raw, (args.width, args.height), interpolation=cv2.INTER_LANCZOS4)
            for _ in range(3):  # 20 ticks/s -> 60fps CFR
                writer.append_data(raw)

        if not args.no_realtime:
            now = time.perf_counter()
            wait = tick_interval - (now - last_tick_time)
            if wait > 0:
                time.sleep(wait)
            last_tick_time = time.perf_counter()

    try:
        print("Launching Minecraft showcase world (~30s)...", flush=True)
        obs = env.reset()
        tracker.reset(obs)
        last_tick_time = time.perf_counter()
        print("World ready! Watching AI play (no training updates).", flush=True)

        step = 0
        while args.steps <= 0 or step < args.steps:
            obs_input = obs["pov_stack"] if agent_cfg.frame_stack > 1 else obs["pov"]
            if np.random.rand() < args.eps:
                action = int(np.random.randint(0, agent_cfg.num_actions))
            else:
                action = agent.select_action(obs_input, greedy=True)

            obs, _, done, info = env.step(action, on_tick=_on_tick)
            prog = tracker.step(obs)
            step += 1

            for achv in prog.get("newly_discovered", []):
                print(f"  [SHOWCASE EVENT] Step {step}: {achv}", flush=True)

            if step % 25 == 0:
                hp = float(obs.get("life_stats", {}).get("life", 20.0))
                print(
                    f"[Watch Step {step:05d}] act={info.get('action_name', '-'):<12s} | "
                    f"HP={hp:4.1f} | mined={int(prog['blocks_mined'])} pick={int(prog['items_picked'])} "
                    f"disp={prog['max_displacement']:.1f}m | pitch={info.get('pitch', 0.0):+4.0f}",
                    flush=True,
                )

            if done:
                print(f"[RESPAWN] Died at watch step {step}; resetting world...", flush=True)
                obs = env.reset()
                tracker.reset(obs)
                last_tick_time = time.perf_counter()

    except KeyboardInterrupt:
        print("\nStopped showcase mode cleanly.")
    finally:
        if writer is not None:
            writer.close()
            print(f"Saved showcase video -> {args.record}")
        env.close()


if __name__ == "__main__":
    watch(parse_args())
