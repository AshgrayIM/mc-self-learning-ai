"""Single-command training & auto-resume runner for Minecraft 64x64 Self-Learning AI.

Features:
- Visual CNN + ICM curiosity + Dueling Double DQN + Dual-Memory Replay + Sleep Consolidation
- Automatic checkpoint save/resume (`checkpoints/<run_name>/latest.pt`)
- TensorBoard logging (`runs/<run_name>`) for curiosity reward, losses, sleep metrics, and survival steps
- Periodic MP4 gameplay recording (`videos/<run_name>/ep_XXXX.mp4`) every N episodes
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import imageio.v2 as imageio
import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import minerl  # noqa: E402, F401
from mc_ai.action_space import DiscreteExplorationWrapper  # noqa: E402
from mc_ai.agent import AgentConfig, SelfLearningAgent  # noqa: E402
from mc_ai.env_spec import make_exploration_env  # noqa: E402
from mc_ai.live_viewer import LiveMonitorViewer, compose_hud_frame  # noqa: E402


def load_yaml_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def make_comparison_frame(pov_64: np.ndarray, raw_pov: Optional[np.ndarray]) -> np.ndarray:
    """Create a 512x256 side-by-side frame: [256x256 Raw View | 64x64 AI View (4x nearest)]."""
    ai_view = np.repeat(np.repeat(pov_64, 4, axis=0), 4, axis=1)
    if raw_pov is not None and raw_pov.shape == ai_view.shape:
        return np.concatenate([raw_pov, ai_view], axis=1)
    return ai_view


def save_episode_video(frames: List[np.ndarray], output_path: Path, fps: int) -> None:
    if not frames:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(output_path), fps=fps, codec="libx264", quality=8) as writer:
        for frame in frames:
            writer.append_data(frame)


def extract_xz(obs: dict) -> Optional[tuple[float, float]]:
    loc = obs.get("location_stats")
    if not isinstance(loc, dict):
        return None
    if "xpos" in loc and "zpos" in loc:
        return float(loc["xpos"]), float(loc["zpos"])
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train / Resume Minecraft 64x64 Self-Learning AI")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--run-name", default=None, help="Experiment name (used for runs/, checkpoints/, videos/)")
    parser.add_argument("--total-steps", type=int, default=None, help="Total agent decision steps target")
    parser.add_argument("--episode-steps", type=int, default=None, help="Max agent decision steps per episode")
    parser.add_argument("--action-repeat", type=int, default=None, help="Minecraft ticks per agent decision")
    parser.add_argument("--sleep-every-episodes", type=int, default=None, help="Run sleep consolidation every N episodes")
    parser.add_argument("--sleep-steps", type=int, default=None, help="Offline gradient steps per sleep phase")
    parser.add_argument("--video-every", type=int, default=None, help="Save MP4 gameplay video every N episodes")
    parser.add_argument("--checkpoint-every-episodes", type=int, default=None, help="Save checkpoint every N episodes")
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--live-view", action="store_true", help="Open real-time OpenCV gameplay & HUD viewer window")
    parser.add_argument("--live-port", type=int, default=0, help="Optional localhost port for browser MJPEG live stream (e.g. 8080)")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh instead of resuming latest.pt")
    return parser.parse_args()


def merge_config(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_yaml_config(Path(args.config))
    overrides = {
        "run_name": args.run_name,
        "total_steps": args.total_steps,
        "episode_steps": args.episode_steps,
        "action_repeat": args.action_repeat,
        "sleep_every_episodes": args.sleep_every_episodes,
        "sleep_steps": args.sleep_steps,
        "video_every": args.video_every,
        "checkpoint_every_episodes": args.checkpoint_every_episodes,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }
    for key, val in overrides.items():
        if val is not None:
            cfg[key] = val
    if args.live_view:
        cfg["live_view"] = True
    if args.live_port and args.live_port > 0:
        cfg["live_port"] = args.live_port
    return cfg


def train(cfg: Dict[str, Any], resume: bool = True) -> None:
    run_name = str(cfg.get("run_name", "mc_curiosity_v1"))
    total_steps_target = int(cfg.get("total_steps", 20_000))
    episode_steps = int(cfg.get("episode_steps", 250))
    action_repeat = int(cfg.get("action_repeat", 4))
    warmup_steps = int(cfg.get("warmup_steps", 64))
    update_every = int(cfg.get("update_every", 1))
    sleep_every_episodes = int(cfg.get("sleep_every_episodes", 1))
    sleep_steps = int(cfg.get("sleep_steps", 32))
    checkpoint_every_episodes = int(cfg.get("checkpoint_every_episodes", 2))
    video_every = int(cfg.get("video_every", 2))
    video_fps = int(cfg.get("video_fps", 15))
    obs_size = int(cfg.get("obs_size", 64))
    render_size = int(cfg.get("render_size", 256))
    env_id = str(cfg.get("env_id", "MineRLExplore64-v0"))

    ckpt_dir = PROJECT_ROOT / "checkpoints" / run_name
    latest_ckpt = ckpt_dir / "latest.pt"
    tb_dir = PROJECT_ROOT / "runs" / run_name
    video_dir = PROJECT_ROOT / "videos" / run_name

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Starting Self-Learning AI Training: {run_name} ===")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"TensorBoard dir: {tb_dir}")
    print(f"Checkpoint dir:  {ckpt_dir}")
    print(f"Video dir:       {video_dir}")

    base_env = make_exploration_env(
        env_id=env_id,
        obs_size=obs_size,
        render_resolution=(render_size, render_size),
        max_episode_steps=episode_steps * action_repeat + 20,
    )
    env = DiscreteExplorationWrapper(base_env, action_repeat=action_repeat)

    agent_cfg = AgentConfig(
        num_actions=env.action_space.n,
        feature_dim=int(cfg.get("feature_dim", 256)),
        hidden_dim=int(cfg.get("hidden_dim", 256)),
        gamma=float(cfg.get("gamma", 0.99)),
        q_lr=float(cfg.get("q_lr", 3e-4)),
        icm_lr=float(cfg.get("icm_lr", 3e-4)),
        icm_beta=float(cfg.get("icm_beta", 0.2)),
        intrinsic_reward_scale=float(cfg.get("intrinsic_reward_scale", 1.0)),
        extrinsic_reward_weight=float(cfg.get("extrinsic_reward_weight", 0.0)),
        batch_size=int(cfg.get("batch_size", 64)),
        short_term_capacity=int(cfg.get("short_term_capacity", 20_000)),
        long_term_capacity=int(cfg.get("long_term_capacity", 20_000)),
        long_term_ratio=float(cfg.get("long_term_ratio", 0.35)),
        sleep_long_term_ratio=float(cfg.get("sleep_long_term_ratio", 0.5)),
        sleep_distill_coef=float(cfg.get("sleep_distill_coef", 0.25)),
        sleep_steps=sleep_steps,
        target_tau=float(cfg.get("target_tau", 0.01)),
        eps_start=float(cfg.get("eps_start", 0.9)),
        eps_end=float(cfg.get("eps_end", 0.1)),
        eps_decay_steps=int(cfg.get("eps_decay_steps", 10_000)),
        max_grad_norm=float(cfg.get("max_grad_norm", 5.0)),
        seed=int(cfg.get("seed", 42)),
    )
    agent = SelfLearningAgent(agent_cfg, device=device)

    if resume and latest_ckpt.exists():
        agent.load_checkpoint(latest_ckpt)
        print(
            f"[RESUME] Loaded checkpoint {latest_ckpt} | "
            f"total_steps={agent.total_steps}, total_episodes={agent.total_episodes}, sleep_cycles={agent.sleep_cycles}"
        )
    else:
        print("[INIT] Starting fresh training run.")

    if agent.total_steps >= total_steps_target:
        print(
            f"Target total_steps ({total_steps_target}) already reached "
            f"(current={agent.total_steps}). Increase --total-steps to continue."
        )
        env.close()
        return

    writer = SummaryWriter(log_dir=str(tb_dir))
    live_view = bool(cfg.get("live_view", False))
    live_port = int(cfg.get("live_port", 0))
    viewer: Optional[LiveMonitorViewer] = None
    if live_view or live_port > 0:
        viewer = LiveMonitorViewer(enable_window=live_view, web_port=live_port)

    session_start = time.time()
    session_steps = 0

    try:
        while agent.total_steps < total_steps_target:
            ep_idx = agent.total_episodes + 1
            record_video = video_every > 0 and (ep_idx % video_every == 0 or ep_idx == 1)
            frames: List[np.ndarray] = []

            t_reset = time.time()
            obs = env.reset()
            reset_sec = time.time() - t_reset
            pov = obs["pov"]
            start_xz = extract_xz(obs)
            max_disp = 0.0
            last_raw_cur = 0.0
            last_norm_cur = 0.0

            if record_video:
                frames.append(make_comparison_frame(pov, getattr(base_env, "last_raw_pov", None)))
            if viewer is not None and viewer.active:
                viewer.show_rgb(
                    compose_hud_frame(
                        pov_64=pov,
                        raw_pov=getattr(base_env, "last_raw_pov", None),
                        episode=ep_idx,
                        step=agent.total_steps,
                        total_steps=total_steps_target,
                        action_name="reset",
                        curiosity_raw=0.0,
                        curiosity_norm=0.0,
                        displacement=0.0,
                        epsilon=agent.epsilon,
                        sleep_cycles=agent.sleep_cycles,
                    )
                )

            ep_steps = 0
            ep_raw_curiosity = 0.0
            ep_norm_curiosity = 0.0
            ep_td_losses: List[float] = []
            ep_icm_losses: List[float] = []
            ep_start = time.time()

            while ep_steps < episode_steps and agent.total_steps < total_steps_target:
                action = agent.select_action(pov)

                def _on_tick(tick_obs: dict, act_name: str) -> None:
                    if viewer is not None and viewer.active:
                        viewer.show_rgb(
                            compose_hud_frame(
                                pov_64=tick_obs["pov"],
                                raw_pov=getattr(base_env, "last_raw_pov", None),
                                episode=ep_idx,
                                step=agent.total_steps,
                                total_steps=total_steps_target,
                                action_name=act_name,
                                curiosity_raw=last_raw_cur,
                                curiosity_norm=last_norm_cur,
                                displacement=max_disp,
                                epsilon=agent.epsilon,
                                sleep_cycles=agent.sleep_cycles,
                            )
                        )

                next_obs, ext_reward, done, info = env.step(
                    action,
                    on_tick=_on_tick if (viewer is not None and viewer.active) else None,
                )
                next_pov = next_obs["pov"]

                cur_xz = extract_xz(next_obs)
                if start_xz is not None and cur_xz is not None:
                    disp = math.hypot(cur_xz[0] - start_xz[0], cur_xz[1] - start_xz[1])
                    if disp > max_disp:
                        max_disp = disp

                obs_m = agent.observe(pov, action, ext_reward, next_pov, done)
                last_raw_cur = obs_m["raw_intrinsic_reward"]
                last_norm_cur = obs_m["norm_intrinsic_reward"]
                ep_raw_curiosity += last_raw_cur
                ep_norm_curiosity += last_norm_cur
                ep_steps += 1
                session_steps += 1

                if record_video:
                    frames.append(make_comparison_frame(next_pov, getattr(base_env, "last_raw_pov", None)))

                if viewer is not None and viewer.active:
                    viewer.show_rgb(
                        compose_hud_frame(
                            pov_64=next_pov,
                            raw_pov=getattr(base_env, "last_raw_pov", None),
                            episode=ep_idx,
                            step=agent.total_steps,
                            total_steps=total_steps_target,
                            action_name=str(info.get("action_name", "-")),
                            curiosity_raw=last_raw_cur,
                            curiosity_norm=last_norm_cur,
                            displacement=max_disp,
                            epsilon=agent.epsilon,
                            sleep_cycles=agent.sleep_cycles,
                        )
                    )

                step_num = agent.total_steps
                writer.add_scalar("curiosity/raw_step", obs_m["raw_intrinsic_reward"], step_num)
                writer.add_scalar("curiosity/norm_step", obs_m["norm_intrinsic_reward"], step_num)

                if len(agent.replay_buffer) >= warmup_steps and (step_num % update_every == 0):
                    wake_m = agent.wake_update()
                    if wake_m is not None:
                        ep_td_losses.append(wake_m["td_loss"])
                        ep_icm_losses.append(wake_m["icm_loss"])
                        writer.add_scalar("loss/td_loss", wake_m["td_loss"], step_num)
                        writer.add_scalar("loss/icm_total", wake_m["icm_loss"], step_num)
                        writer.add_scalar("loss/icm_inverse", wake_m["icm_inverse_loss"], step_num)
                        writer.add_scalar("loss/icm_forward", wake_m["icm_forward_loss"], step_num)
                        writer.add_scalar("q/mean_q", wake_m["mean_q"], step_num)

                pov = next_pov
                if done:
                    break

            agent.total_episodes += 1
            ep_elapsed = max(time.time() - ep_start, 1e-6)
            ep_sps = ep_steps / ep_elapsed
            mean_raw_cur = ep_raw_curiosity / max(ep_steps, 1)
            mean_norm_cur = ep_norm_curiosity / max(ep_steps, 1)
            mean_td = float(np.mean(ep_td_losses)) if ep_td_losses else 0.0
            mean_icm = float(np.mean(ep_icm_losses)) if ep_icm_losses else 0.0

            writer.add_scalar("episode/survival_steps", ep_steps, agent.total_episodes)
            writer.add_scalar("episode/mean_curiosity_raw", mean_raw_cur, agent.total_episodes)
            writer.add_scalar("episode/mean_curiosity_norm", mean_norm_cur, agent.total_episodes)
            writer.add_scalar("episode/total_curiosity_norm", ep_norm_curiosity, agent.total_episodes)
            writer.add_scalar("episode/max_displacement", max_disp, agent.total_episodes)
            writer.add_scalar("episode/epsilon", agent.epsilon, agent.total_episodes)
            writer.add_scalar("perf/decision_steps_per_sec", ep_sps, agent.total_episodes)

            mem_stats = agent.replay_buffer.stats()
            writer.add_scalar("memory/short_term_size", mem_stats["short_term_size"], agent.total_steps)
            writer.add_scalar("memory/long_term_size", mem_stats["long_term_size"], agent.total_steps)

            # Periodic offline sleep / consolidation phase
            sleep_str = ""
            if sleep_every_episodes > 0 and (agent.total_episodes % sleep_every_episodes == 0):
                if viewer is not None and viewer.active:
                    viewer.show_rgb(
                        compose_hud_frame(
                            pov_64=pov,
                            raw_pov=getattr(base_env, "last_raw_pov", None),
                            episode=agent.total_episodes,
                            step=agent.total_steps,
                            total_steps=total_steps_target,
                            action_name="SLEEP",
                            curiosity_raw=last_raw_cur,
                            curiosity_norm=last_norm_cur,
                            displacement=max_disp,
                            epsilon=agent.epsilon,
                            sleep_cycles=agent.sleep_cycles,
                            status_banner="SLEEP PHASE: CONSOLIDATING MEMORY...",
                        )
                    )
                sleep_m = agent.sleep_consolidate(num_steps=sleep_steps)
                if sleep_m["sleep_steps"] > 0:
                    writer.add_scalar("sleep/td_loss", sleep_m["sleep_td_loss"], agent.sleep_cycles)
                    writer.add_scalar("sleep/distill_loss", sleep_m["sleep_distill_loss"], agent.sleep_cycles)
                    writer.add_scalar("sleep/icm_loss", sleep_m["sleep_icm_loss"], agent.sleep_cycles)
                    sleep_str = (
                        f" | sleep#{agent.sleep_cycles}(td={sleep_m['sleep_td_loss']:.3f}, "
                        f"distill={sleep_m['sleep_distill_loss']:.4f}, icm={sleep_m['sleep_icm_loss']:.3f})"
                    )

            video_str = ""
            if record_video and frames:
                video_path = video_dir / f"ep_{agent.total_episodes:04d}_step_{agent.total_steps:07d}.mp4"
                save_episode_video(frames, video_path, fps=video_fps)
                video_str = f" | video={video_path.name}"

            if checkpoint_every_episodes > 0 and (agent.total_episodes % checkpoint_every_episodes == 0):
                agent.save_checkpoint(latest_ckpt)
                snap_ckpt = ckpt_dir / f"ep_{agent.total_episodes:04d}_step_{agent.total_steps:07d}.pt"
                agent.save_checkpoint(snap_ckpt)

            print(
                f"[Ep {agent.total_episodes:04d} | Step {agent.total_steps}/{total_steps_target}] "
                f"surv={ep_steps} (reset {reset_sec:.1f}s, {ep_sps:.1f} dec/s) | "
                f"cur={mean_raw_cur:.4f} (norm {mean_norm_cur:.3f}) | "
                f"disp={max_disp:.1f}m | eps={agent.epsilon:.2f} | "
                f"td={mean_td:.3f} icm={mean_icm:.3f}"
                f"{sleep_str}{video_str}",
                flush=True,
            )

    except KeyboardInterrupt:
        print("\n[INTERRUPT] Gracefully stopping training and saving latest checkpoint...")
    finally:
        agent.save_checkpoint(latest_ckpt)
        if viewer is not None:
            viewer.close()
        writer.flush()
        writer.close()
        env.close()
        elapsed_total = time.time() - session_start
        print(
            f"=== Training Session Finished ===\n"
            f"Saved latest checkpoint: {latest_ckpt}\n"
            f"Total steps: {agent.total_steps} (+{session_steps} this session in {elapsed_total:.1f}s)\n"
            f"Total episodes: {agent.total_episodes} | Sleep cycles: {agent.sleep_cycles}"
        )


if __name__ == "__main__":
    cli_args = parse_args()
    merged_cfg = merge_config(cli_args)
    train(merged_cfg, resume=not cli_args.no_resume)
