"""Single-command training & auto-resume runner (v2) for Self-Progressing Minecraft 64x64 AI.

Features:
- 4-frame stacked IMPALA Residual CNN + Dueling Double DQN + ICM + Dual-Memory Sleep Consolidation
- Parallel Minecraft instances (`--num-envs N`) with `MINERL_TMP_INSTANCES=1` + RTX bfloat16 AMP
- Soft pitch guard + sustained mining actions + hierarchical discovery/progression intrinsic rewards
- Automatic checkpoint save/resume (`checkpoints/<run_name>/latest.pt`)
- TensorBoard logging (`runs/<run_name>`) + periodic MP4 recordings (`videos/<run_name>`)
- Optional live OpenCV HUD viewer (`--live-view`) & browser MJPEG stream (`--live-port 8080`)
"""

from __future__ import annotations

import argparse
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

from mc_ai.agent import AgentConfig, SelfLearningAgent  # noqa: E402
from mc_ai.live_viewer import LiveMonitorViewer, compose_hud_frame  # noqa: E402
from mc_ai.vec_env import make_vec_env  # noqa: E402


def load_yaml_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_episode_video(frames: List[np.ndarray], output_path: Path, fps: int) -> None:
    if not frames:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(output_path), fps=fps, codec="libx264", quality=8) as writer:
        for frame in frames:
            writer.append_data(frame)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train / Resume Minecraft 64x64 Self-Progressing AI (v2)")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--run-name", default=None, help="Experiment name (used for runs/, checkpoints/, videos/)")
    parser.add_argument("--num-envs", type=int, default=None, help="Number of parallel Minecraft environments")
    parser.add_argument("--total-steps", type=int, default=None, help="Total agent decision steps target")
    parser.add_argument("--episode-steps", type=int, default=None, help="Max agent decision steps per episode")
    parser.add_argument("--action-repeat", type=int, default=None, help="Base Minecraft ticks per decision")
    parser.add_argument("--updates-per-step", type=int, default=None, help="GPU gradient updates per vec step")
    parser.add_argument("--sleep-every-episodes", type=int, default=None, help="Run sleep consolidation every N episodes")
    parser.add_argument("--sleep-steps", type=int, default=None, help="Offline gradient steps per sleep phase")
    parser.add_argument("--video-every", type=int, default=None, help="Save worker-0 MP4 video every N episodes")
    parser.add_argument("--checkpoint-every-episodes", type=int, default=None, help="Save checkpoint every N episodes")
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--live-view", action="store_true", help="Open real-time OpenCV gameplay & HUD viewer window")
    parser.add_argument("--live-port", type=int, default=0, help="Optional localhost port for browser MJPEG stream (e.g. 8080)")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh instead of resuming latest.pt")
    return parser.parse_args()


def merge_config(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_yaml_config(Path(args.config))
    overrides = {
        "run_name": args.run_name,
        "num_envs": args.num_envs,
        "total_steps": args.total_steps,
        "episode_steps": args.episode_steps,
        "action_repeat": args.action_repeat,
        "updates_per_step": args.updates_per_step,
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
    run_name = str(cfg.get("run_name", "mc_progress_v2"))
    num_envs = max(1, int(cfg.get("num_envs", 4)))
    total_steps_target = int(cfg.get("total_steps", 50_000))
    warmup_steps = int(cfg.get("warmup_steps", 256))
    sleep_every_episodes = int(cfg.get("sleep_every_episodes", 4))
    sleep_steps = int(cfg.get("sleep_steps", 48))
    checkpoint_every_episodes = int(cfg.get("checkpoint_every_episodes", 4))
    video_every = int(cfg.get("video_every", 4))
    video_fps = int(cfg.get("video_fps", 15))
    live_view = bool(cfg.get("live_view", False))
    live_port = int(cfg.get("live_port", 0))

    ckpt_dir = PROJECT_ROOT / "checkpoints" / run_name
    latest_ckpt = ckpt_dir / "latest.pt"
    tb_dir = PROJECT_ROOT / "runs" / run_name
    video_dir = PROJECT_ROOT / "videos" / run_name

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Starting Self-Progressing AI Training (v2): {run_name} ===")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"Parallel Envs:   {num_envs} | Frame Stack: {cfg.get('frame_stack', 4)} | Batch: {cfg.get('batch_size', 256)} | AMP: {cfg.get('use_amp', True)}")
    print(f"TensorBoard dir: {tb_dir}")
    print(f"Checkpoint dir:  {ckpt_dir}")
    print(f"Video dir:       {video_dir}")

    vec_env = make_vec_env(cfg, num_envs=num_envs, capture_worker0_raw=(live_view or live_port > 0 or video_every > 0))

    agent_cfg = AgentConfig(
        num_actions=vec_env.action_space.n,
        frame_stack=int(cfg.get("frame_stack", 4)),
        feature_dim=int(cfg.get("feature_dim", 512)),
        hidden_dim=int(cfg.get("hidden_dim", 512)),
        gamma=float(cfg.get("gamma", 0.99)),
        q_lr=float(cfg.get("q_lr", 3e-4)),
        icm_lr=float(cfg.get("icm_lr", 3e-4)),
        icm_beta=float(cfg.get("icm_beta", 0.2)),
        intrinsic_reward_scale=float(cfg.get("intrinsic_reward_scale", 1.0)),
        progression_reward_weight=float(cfg.get("progression_reward_weight", 1.0)),
        extrinsic_reward_weight=float(cfg.get("extrinsic_reward_weight", 0.0)),
        batch_size=int(cfg.get("batch_size", 256)),
        updates_per_step=int(cfg.get("updates_per_step", 2)),
        short_term_capacity=int(cfg.get("short_term_capacity", 30_000)),
        long_term_capacity=int(cfg.get("long_term_capacity", 30_000)),
        long_term_ratio=float(cfg.get("long_term_ratio", 0.35)),
        sleep_long_term_ratio=float(cfg.get("sleep_long_term_ratio", 0.5)),
        sleep_distill_coef=float(cfg.get("sleep_distill_coef", 0.25)),
        sleep_steps=sleep_steps,
        target_tau=float(cfg.get("target_tau", 0.01)),
        eps_start=float(cfg.get("eps_start", 0.85)),
        eps_end=float(cfg.get("eps_end", 0.08)),
        eps_decay_steps=int(cfg.get("eps_decay_steps", 15_000)),
        max_grad_norm=float(cfg.get("max_grad_norm", 5.0)),
        use_amp=bool(cfg.get("use_amp", True)),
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
        print("[INIT] Starting fresh v2 training run.")

    if agent.total_steps >= total_steps_target:
        print(
            f"Target total_steps ({total_steps_target}) already reached "
            f"(current={agent.total_steps}). Increase --total-steps to continue."
        )
        vec_env.close()
        return

    writer = SummaryWriter(log_dir=str(tb_dir))
    viewer: Optional[LiveMonitorViewer] = None

    t_reset = time.time()
    print(f"Launching {num_envs} Minecraft instance(s) (usually 30~50s, please wait)...", flush=True)
    obs_stacks, povs, w0_raw = vec_env.reset()
    print(f"All {num_envs} Minecraft instance(s) ready in {time.time() - t_reset:.1f}s!", flush=True)

    # Open the live OpenCV window AFTER Minecraft instances finish booting so Windows never marks it "Not Responding"
    if live_view or live_port > 0:
        viewer = LiveMonitorViewer(enable_window=live_view, web_port=live_port)
        viewer.show_rgb(
            compose_hud_frame(
                pov_64=povs[0],
                raw_pov=w0_raw,
                episode=agent.total_episodes + 1,
                step=agent.total_steps,
                total_steps=total_steps_target,
                action_name="ready",
                epsilon=agent.epsilon,
                sleep_cycles=agent.sleep_cycles,
                num_envs=num_envs,
            )
        )

    # Track per-worker episode stats for logging
    w_cur_raw = [0.0] * num_envs
    w_cur_norm = [0.0] * num_envs
    w_prog_r = [0.0] * num_envs
    w_steps = [0] * num_envs
    w0_frames: List[np.ndarray] = []
    w0_ep_count = 0
    w0_recording = video_every > 0

    last_td_loss = 0.0
    last_icm_loss = 0.0
    last_w0_cur_raw = 0.0
    last_w0_cur_norm = 0.0
    last_w0_info: Dict[str, Any] = {}

    session_start = time.time()
    session_steps = 0
    last_log_time = session_start
    last_log_steps = 0
    last_sleep_ep = agent.total_episodes
    last_ckpt_ep = agent.total_episodes

    try:
        while agent.total_steps < total_steps_target:
            actions = agent.select_actions_batch(obs_stacks)

            on_tick_cb = None
            if num_envs == 1 and viewer is not None and viewer.active:
                def _on_tick(tick_obs: dict, act_name: str) -> None:
                    raw = vec_env.resize_wrapper.last_raw_pov if vec_env.resize_wrapper is not None else None
                    viewer.show_rgb(
                        compose_hud_frame(
                            pov_64=tick_obs["pov"],
                            raw_pov=raw,
                            episode=agent.total_episodes + 1,
                            step=agent.total_steps,
                            total_steps=total_steps_target,
                            action_name=act_name,
                            curiosity_raw=last_w0_cur_raw,
                            curiosity_norm=last_w0_cur_norm,
                            displacement=float(last_w0_info.get("max_displacement", 0.0)),
                            epsilon=agent.epsilon,
                            sleep_cycles=agent.sleep_cycles,
                            blocks_mined=int(last_w0_info.get("blocks_mined", 0)),
                            items_picked=int(last_w0_info.get("items_picked", 0)),
                            unique_discoveries=int(last_w0_info.get("unique_discoveries", 0)),
                            num_envs=num_envs,
                            pitch=float(tick_obs.get("location_stats", {}).get("pitch", 0.0)),
                        )
                    )
                on_tick_cb = _on_tick

            step_res = vec_env.step(actions, on_tick=on_tick_cb)

            # Use terminal_obs_stack for transitions where an episode ended and auto-reset
            next_obs_for_buffer = np.stack(
                [
                    step_res.infos[i]["terminal_obs_stack"] if step_res.dones[i] else step_res.obs_stacks[i]
                    for i in range(num_envs)
                ],
                axis=0,
            )

            obs_metrics = agent.observe_batch(
                obs_batch=obs_stacks,
                actions=actions,
                extrinsic_rewards=step_res.extrinsic_rewards,
                next_obs_batch=next_obs_for_buffer,
                dones=step_res.dones,
                progression_rewards=step_res.progression_rewards,
            )
            session_steps += num_envs

            for i in range(num_envs):
                w_cur_raw[i] += obs_metrics[i]["raw_intrinsic_reward"]
                w_cur_norm[i] += obs_metrics[i]["norm_intrinsic_reward"]
                w_prog_r[i] += obs_metrics[i]["progression_reward"]
                w_steps[i] += 1

            last_w0_cur_raw = obs_metrics[0]["raw_intrinsic_reward"]
            last_w0_cur_norm = obs_metrics[0]["norm_intrinsic_reward"]
            last_w0_info = step_res.infos[0]

            step_num = agent.total_steps
            mean_raw_cur = float(np.mean([m["raw_intrinsic_reward"] for m in obs_metrics]))
            mean_norm_cur = float(np.mean([m["norm_intrinsic_reward"] for m in obs_metrics]))
            mean_prog_r = float(np.mean(step_res.progression_rewards))
            writer.add_scalar("curiosity/raw_step", mean_raw_cur, step_num)
            writer.add_scalar("curiosity/norm_step", mean_norm_cur, step_num)
            writer.add_scalar("progression/reward_step", mean_prog_r, step_num)

            # Batched GPU Wake Updates (scale updates with parallel envs to keep RTX 4080 Super busy)
            if len(agent.replay_buffer) >= warmup_steps:
                wake_m = agent.wake_update()
                if wake_m is not None:
                    last_td_loss = wake_m["td_loss"]
                    last_icm_loss = wake_m["icm_loss"]
                    writer.add_scalar("loss/td_loss", wake_m["td_loss"], step_num)
                    writer.add_scalar("loss/icm_total", wake_m["icm_loss"], step_num)
                    writer.add_scalar("loss/icm_inverse", wake_m["icm_inverse_loss"], step_num)
                    writer.add_scalar("loss/icm_forward", wake_m["icm_forward_loss"], step_num)
                    writer.add_scalar("q/mean_q", wake_m["mean_q"], step_num)

            # Compose HUD frame for worker 0 live view and/or video recording
            if (viewer is not None and viewer.active) or w0_recording:
                hud_frame = compose_hud_frame(
                    pov_64=step_res.povs[0],
                    raw_pov=step_res.worker0_raw_pov,
                    episode=agent.total_episodes + 1,
                    step=agent.total_steps,
                    total_steps=total_steps_target,
                    action_name=str(last_w0_info.get("action_name", "-")),
                    curiosity_raw=last_w0_cur_raw,
                    curiosity_norm=last_w0_cur_norm,
                    displacement=float(last_w0_info.get("max_displacement", 0.0)),
                    epsilon=agent.epsilon,
                    sleep_cycles=agent.sleep_cycles,
                    blocks_mined=int(last_w0_info.get("blocks_mined", 0)),
                    items_picked=int(last_w0_info.get("items_picked", 0)),
                    unique_discoveries=int(last_w0_info.get("unique_discoveries", 0)),
                    num_envs=num_envs,
                    pitch=float(last_w0_info.get("pitch", 0.0)),
                )
                if viewer is not None and viewer.active:
                    viewer.show_rgb(hud_frame)
                if w0_recording:
                    w0_frames.append(hud_frame)

            # Handle completed episodes across any worker
            for i in range(num_envs):
                if step_res.dones[i]:
                    summary = step_res.infos[i]["episode_summary"]
                    agent.total_episodes += 1
                    ep = agent.total_episodes
                    ep_len = max(1, w_steps[i])
                    ep_cur_raw_mean = w_cur_raw[i] / ep_len
                    ep_cur_norm_mean = w_cur_norm[i] / ep_len
                    ep_prog_total = w_prog_r[i]

                    now = time.time()
                    sps = session_steps / max(now - session_start, 1e-6)

                    writer.add_scalar("episode/survival_steps", summary["survival_steps"], ep)
                    writer.add_scalar("episode/mean_curiosity_raw", ep_cur_raw_mean, ep)
                    writer.add_scalar("episode/mean_curiosity_norm", ep_cur_norm_mean, ep)
                    writer.add_scalar("episode/progression_reward", ep_prog_total, ep)
                    writer.add_scalar("episode/max_displacement", summary["max_displacement"], ep)
                    writer.add_scalar("episode/visited_cells", summary["visited_cells"], ep)
                    writer.add_scalar("episode/blocks_mined", summary["blocks_mined"], ep)
                    writer.add_scalar("episode/items_picked", summary["items_picked"], ep)
                    writer.add_scalar("episode/items_crafted", summary["items_crafted"], ep)
                    writer.add_scalar("episode/unique_discoveries", summary["unique_discoveries"], ep)
                    writer.add_scalar("episode/epsilon", agent.epsilon, ep)
                    writer.add_scalar("perf/total_decision_steps_per_sec", sps, ep)

                    mem_stats = agent.replay_buffer.stats()
                    writer.add_scalar("memory/short_term_size", mem_stats["short_term_size"], agent.total_steps)
                    writer.add_scalar("memory/long_term_size", mem_stats["long_term_size"], agent.total_steps)

                    video_str = ""
                    if i == 0:
                        w0_ep_count += 1
                        if w0_recording and w0_frames:
                            vpath = video_dir / f"ep_{ep:04d}_step_{agent.total_steps:07d}.mp4"
                            save_episode_video(w0_frames, vpath, fps=video_fps)
                            video_str = f" | video={vpath.name}"
                        w0_frames = []
                        w0_recording = video_every > 0 and ((w0_ep_count + 1) % video_every == 0)

                    # Periodic sleep consolidation
                    sleep_str = ""
                    if sleep_every_episodes > 0 and (ep - last_sleep_ep) >= sleep_every_episodes:
                        last_sleep_ep = ep
                        if viewer is not None and viewer.active:
                            viewer.show_rgb(
                                compose_hud_frame(
                                    pov_64=step_res.povs[0],
                                    raw_pov=step_res.worker0_raw_pov,
                                    episode=ep,
                                    step=agent.total_steps,
                                    total_steps=total_steps_target,
                                    action_name="SLEEP",
                                    curiosity_raw=last_w0_cur_raw,
                                    curiosity_norm=last_w0_cur_norm,
                                    displacement=float(summary["max_displacement"]),
                                    epsilon=agent.epsilon,
                                    sleep_cycles=agent.sleep_cycles,
                                    blocks_mined=int(summary["blocks_mined"]),
                                    items_picked=int(summary["items_picked"]),
                                    unique_discoveries=int(summary["unique_discoveries"]),
                                    num_envs=num_envs,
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

                    if checkpoint_every_episodes > 0 and (ep - last_ckpt_ep) >= checkpoint_every_episodes:
                        last_ckpt_ep = ep
                        agent.save_checkpoint(latest_ckpt)
                        agent.save_checkpoint(ckpt_dir / f"ep_{ep:04d}_step_{agent.total_steps:07d}.pt")

                    print(
                        f"[Ep {ep:04d} W{i} | Step {agent.total_steps}/{total_steps_target}] "
                        f"surv={summary['survival_steps']} ({sps:.1f} dec/s) | "
                        f"mined={int(summary['blocks_mined'])} pick={int(summary['items_picked'])} "
                        f"disc={int(summary['unique_discoveries'])} cells={int(summary['visited_cells'])} "
                        f"disp={summary['max_displacement']:.1f}m | "
                        f"cur={ep_cur_raw_mean:.3f} prog={ep_prog_total:.1f} | "
                        f"eps={agent.epsilon:.2f} td={last_td_loss:.3f} icm={last_icm_loss:.3f}"
                        f"{sleep_str}{video_str}",
                        flush=True,
                    )

                    w_cur_raw[i] = 0.0
                    w_cur_norm[i] = 0.0
                    w_prog_r[i] = 0.0
                    w_steps[i] = 0

            obs_stacks = step_res.obs_stacks

    except KeyboardInterrupt:
        print("\n[INTERRUPT] Gracefully stopping training and saving latest checkpoint...")
    finally:
        agent.save_checkpoint(latest_ckpt)
        if viewer is not None:
            viewer.close()
        writer.flush()
        writer.close()
        vec_env.close()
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
