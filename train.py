"""Continuous-World Self-Progressing Minecraft 64x64 AI Trainer (v2.1).

Features:
- Continuous World: never resets worlds on short timers; each Minecraft world persists until death.
- Step-based Sleep Consolidation & Auto-Resume Checkpoints (`checkpoints/<run_name>/latest.pt`).
- Automatic Achievement Highlight Clips (`videos/<run_name>/achievements/`):
  records editing-ready MP4 clips ONLY when unlocking first-time milestones/discoveries
  (e.g., first wood mined, first stone mined, first item pickup, first craft).
- Parallel Minecraft instances (`--num-envs N`) + 4-frame IMPALA CNN + RTX bfloat16 AMP.
- Live OpenCV HUD window (`--live-view`) & localhost MJPEG stream (`--live-port 8080`).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mc_ai.agent import AgentConfig, SelfLearningAgent  # noqa: E402
from mc_ai.highlight_recorder import AchievementHighlightRecorder  # noqa: E402
from mc_ai.live_viewer import LiveMonitorViewer, compose_hud_frame  # noqa: E402
from mc_ai.vec_env import make_vec_env  # noqa: E402


def load_yaml_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Continuous-World Minecraft 64x64 Self-Progressing AI")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--run-name", default=None, help="Experiment name (used for runs/, checkpoints/, videos/)")
    parser.add_argument("--num-envs", type=int, default=None, help="Number of parallel Minecraft worlds")
    parser.add_argument("--total-steps", type=int, default=None, help="Total agent decision steps target")
    parser.add_argument("--max-life-steps", type=int, default=None, help="0 = infinite continuous world (reset only on death)")
    parser.add_argument("--action-repeat", type=int, default=None, help="Base Minecraft ticks per decision")
    parser.add_argument("--updates-per-step", type=int, default=None, help="GPU gradient updates per vec step")
    parser.add_argument("--log-every-steps", type=int, default=None, help="Print & log summary every N steps")
    parser.add_argument("--sleep-every-steps", type=int, default=None, help="Run sleep consolidation every N steps")
    parser.add_argument("--sleep-steps", type=int, default=None, help="Offline gradient steps per sleep phase")
    parser.add_argument("--checkpoint-every-steps", type=int, default=None, help="Save checkpoint every N steps")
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
        "max_life_steps": args.max_life_steps,
        "action_repeat": args.action_repeat,
        "updates_per_step": args.updates_per_step,
        "log_every_steps": args.log_every_steps,
        "sleep_every_steps": args.sleep_every_steps,
        "sleep_steps": args.sleep_steps,
        "checkpoint_every_steps": args.checkpoint_every_steps,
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
    log_every_steps = int(cfg.get("log_every_steps", 200))
    sleep_every_steps = int(cfg.get("sleep_every_steps", 1000))
    sleep_steps = int(cfg.get("sleep_steps", 48))
    checkpoint_every_steps = int(cfg.get("checkpoint_every_steps", 1000))
    highlight_fps = int(cfg.get("highlight_fps", 15))
    highlight_pre = int(cfg.get("highlight_pre_frames", 90))
    highlight_post = int(cfg.get("highlight_post_frames", 75))
    live_view = bool(cfg.get("live_view", False))
    live_port = int(cfg.get("live_port", 0))

    ckpt_dir = PROJECT_ROOT / "checkpoints" / run_name
    latest_ckpt = ckpt_dir / "latest.pt"
    tb_dir = PROJECT_ROOT / "runs" / run_name
    achievements_video_dir = PROJECT_ROOT / "videos" / run_name / "achievements"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Starting Continuous-World Minecraft AI: {run_name} ===")
    print(f"Device:          {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(
        f"Parallel Worlds: {num_envs} (continuous, no timer resets) | "
        f"Frame Stack: {cfg.get('frame_stack', 4)} | Batch: {cfg.get('batch_size', 256)} | AMP: {cfg.get('use_amp', True)}"
    )
    print(f"TensorBoard dir: {tb_dir}")
    print(f"Checkpoint dir:  {ckpt_dir}")
    print(f"Highlights dir:  {achievements_video_dir} (first-time achievements only)")

    vec_env = make_vec_env(cfg, num_envs=num_envs, capture_worker0_raw=True)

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
            f"total_steps={agent.total_steps}, deaths={agent.total_episodes}, "
            f"sleep_cycles={agent.sleep_cycles}, achievements={len(agent.unlocked_achievements)}"
        )
    else:
        print("[INIT] Starting fresh continuous-world training run.")

    if agent.total_steps >= total_steps_target:
        print(
            f"Target total_steps ({total_steps_target}) already reached "
            f"(current={agent.total_steps}). Increase --total-steps to continue."
        )
        vec_env.close()
        return

    recorder = AchievementHighlightRecorder(
        output_dir=achievements_video_dir,
        fps=highlight_fps,
        pre_frames=highlight_pre,
        post_frames=highlight_post,
        recorded_achievements=agent.recorded_highlights,
    )

    writer = SummaryWriter(log_dir=str(tb_dir))
    viewer: Optional[LiveMonitorViewer] = None

    t_reset = time.time()
    print(f"Launching {num_envs} continuous Minecraft world(s) (usually 30~50s, please wait)...", flush=True)
    obs_stacks, povs, w0_raw = vec_env.reset()
    print(f"All {num_envs} continuous Minecraft world(s) ready in {time.time() - t_reset:.1f}s!", flush=True)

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
                unique_discoveries=len(agent.unlocked_achievements),
                num_envs=num_envs,
            )
        )

    last_td_loss = 0.0
    last_icm_loss = 0.0
    last_w0_cur_raw = 0.0
    last_w0_cur_norm = 0.0
    last_w0_info: Dict[str, Any] = {}
    banner_text = ""
    banner_ttl = 0

    session_start = time.time()
    session_steps = 0
    next_log_step = agent.total_steps + log_every_steps
    next_sleep_step = agent.total_steps + sleep_every_steps if sleep_every_steps > 0 else 10**12
    next_ckpt_step = agent.total_steps + checkpoint_every_steps if checkpoint_every_steps > 0 else 10**12
    window_cur_raw: List[float] = []
    window_prog_r = 0.0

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
                            unique_discoveries=len(agent.unlocked_achievements),
                            num_envs=num_envs,
                            pitch=float(tick_obs.get("location_stats", {}).get("pitch", 0.0)),
                            status_banner=banner_text if banner_ttl > 0 else "",
                        )
                    )
                on_tick_cb = _on_tick

            step_res = vec_env.step(actions, on_tick=on_tick_cb)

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

            last_w0_cur_raw = obs_metrics[0]["raw_intrinsic_reward"]
            last_w0_cur_norm = obs_metrics[0]["norm_intrinsic_reward"]
            last_w0_info = step_res.infos[0]

            step_num = agent.total_steps
            mean_raw_cur = float(np.mean([m["raw_intrinsic_reward"] for m in obs_metrics]))
            mean_norm_cur = float(np.mean([m["norm_intrinsic_reward"] for m in obs_metrics]))
            sum_prog_r = float(sum(step_res.progression_rewards))
            window_cur_raw.append(mean_raw_cur)
            window_prog_r += sum_prog_r

            writer.add_scalar("curiosity/raw_step", mean_raw_cur, step_num)
            writer.add_scalar("curiosity/norm_step", mean_norm_cur, step_num)
            writer.add_scalar("progression/reward_step", sum_prog_r / num_envs, step_num)

            # Check first-time achievements across all workers + trigger highlight clips on Worker 0
            for i in range(num_envs):
                for achv in step_res.infos[i].get("newly_discovered", []):
                    if achv not in agent.unlocked_achievements:
                        agent.unlocked_achievements.add(achv)
                        writer.add_scalar("progression/total_achievements", len(agent.unlocked_achievements), step_num)
                        print(
                            f"  *** [NEW ACHIEVEMENT #{len(agent.unlocked_achievements)}] "
                            f"Step {step_num} (W{i}): {achv} ***",
                            flush=True,
                        )
                    if i == 0 and recorder.trigger(achv, step_num):
                        agent.recorded_highlights.add(achv)
                        banner_text = f"ACHIEVEMENT: {achv}"
                        banner_ttl = 30
                        print(f"  [CLIP] Recording highlight clip for W0 first '{achv}'...", flush=True)

            # Handle genuine deaths (rare in peaceful daytime; only resets that worker)
            for i in range(num_envs):
                if step_res.dones[i]:
                    agent.total_episodes += 1
                    ds = step_res.infos[i].get("death_summary", {})
                    print(
                        f"  [RESPAWN W{i} | Step {step_num}] survived={ds.get('survival_steps', 0)} steps, "
                        f"mined={int(ds.get('blocks_mined', 0))}, disp={ds.get('max_displacement', 0.0):.1f}m",
                        flush=True,
                    )

            # Online GPU wake updates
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

            # Compose Worker 0 HUD frame for live viewer and rolling highlight ring buffer
            active_banner = banner_text if banner_ttl > 0 else ""
            if banner_ttl > 0:
                banner_ttl -= 1

            hud_frame = compose_hud_frame(
                pov_64=step_res.povs[0],
                raw_pov=step_res.worker0_raw_pov,
                episode=agent.total_episodes + 1,
                step=step_num,
                total_steps=total_steps_target,
                action_name=str(last_w0_info.get("action_name", "-")),
                curiosity_raw=last_w0_cur_raw,
                curiosity_norm=last_w0_cur_norm,
                displacement=float(last_w0_info.get("max_displacement", 0.0)),
                epsilon=agent.epsilon,
                sleep_cycles=agent.sleep_cycles,
                blocks_mined=int(last_w0_info.get("blocks_mined", 0)),
                items_picked=int(last_w0_info.get("items_picked", 0)),
                unique_discoveries=len(agent.unlocked_achievements),
                num_envs=num_envs,
                pitch=float(last_w0_info.get("pitch", 0.0)),
                status_banner=active_banner,
            )
            recorder.push_frame(hud_frame)
            if viewer is not None and viewer.active:
                viewer.show_rgb(hud_frame)

            # Step-based Sleep Consolidation (NO world reset!)
            sleep_str = ""
            if step_num >= next_sleep_step:
                next_sleep_step = step_num + sleep_every_steps
                if viewer is not None and viewer.active:
                    viewer.show_rgb(
                        compose_hud_frame(
                            pov_64=step_res.povs[0],
                            raw_pov=step_res.worker0_raw_pov,
                            episode=agent.total_episodes + 1,
                            step=step_num,
                            total_steps=total_steps_target,
                            action_name="SLEEP",
                            curiosity_raw=last_w0_cur_raw,
                            curiosity_norm=last_w0_cur_norm,
                            displacement=float(last_w0_info.get("max_displacement", 0.0)),
                            epsilon=agent.epsilon,
                            sleep_cycles=agent.sleep_cycles,
                            blocks_mined=int(last_w0_info.get("blocks_mined", 0)),
                            items_picked=int(last_w0_info.get("items_picked", 0)),
                            unique_discoveries=len(agent.unlocked_achievements),
                            num_envs=num_envs,
                            pitch=float(last_w0_info.get("pitch", 0.0)),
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
                    print(f"[SLEEP #{agent.sleep_cycles} @ Step {step_num}]{sleep_str}", flush=True)

            # Step-based Checkpoint Save
            if step_num >= next_ckpt_step:
                next_ckpt_step = step_num + checkpoint_every_steps
                agent.save_checkpoint(latest_ckpt)
                agent.save_checkpoint(ckpt_dir / f"step_{step_num:07d}.pt")

            # Periodic Progress Summary Log (without resetting any world)
            if step_num >= next_log_step:
                next_log_step = step_num + log_every_steps
                sps = session_steps / max(time.time() - session_start, 1e-6)
                tot_mined = sum(int(inf.get("blocks_mined", 0)) for inf in step_res.infos)
                tot_picked = sum(int(inf.get("items_picked", 0)) for inf in step_res.infos)
                tot_crafted = sum(int(inf.get("items_crafted", 0)) for inf in step_res.infos)
                max_disp = max(float(inf.get("max_displacement", 0.0)) for inf in step_res.infos)
                tot_cells = sum(int(inf.get("visited_cells", 0)) for inf in step_res.infos)
                avg_cur = float(np.mean(window_cur_raw)) if window_cur_raw else 0.0

                writer.add_scalar("world/blocks_mined_total", tot_mined, step_num)
                writer.add_scalar("world/items_picked_total", tot_picked, step_num)
                writer.add_scalar("world/items_crafted_total", tot_crafted, step_num)
                writer.add_scalar("world/max_displacement", max_disp, step_num)
                writer.add_scalar("world/visited_cells_total", tot_cells, step_num)
                writer.add_scalar("world/epsilon", agent.epsilon, step_num)
                writer.add_scalar("perf/total_decision_steps_per_sec", sps, step_num)
                mem_stats = agent.replay_buffer.stats()
                writer.add_scalar("memory/short_term_size", mem_stats["short_term_size"], step_num)
                writer.add_scalar("memory/long_term_size", mem_stats["long_term_size"], step_num)

                print(
                    f"[Step {step_num:06d}/{total_steps_target} | {sps:.1f} dec/s] "
                    f"mined={tot_mined} pick={tot_picked} craft={tot_crafted} "
                    f"achv={len(agent.unlocked_achievements)} clips={len(recorder.saved_files)} "
                    f"cells={tot_cells} max_disp={max_disp:.1f}m | "
                    f"cur={avg_cur:.3f} prog={window_prog_r:.1f} | "
                    f"eps={agent.epsilon:.2f} td={last_td_loss:.3f} icm={last_icm_loss:.3f}",
                    flush=True,
                )
                window_cur_raw.clear()
                window_prog_r = 0.0

            obs_stacks = step_res.obs_stacks

    except KeyboardInterrupt:
        print("\n[INTERRUPT] Gracefully stopping continuous-world training and saving checkpoint...")
    finally:
        recorder.flush()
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
            f"Sleep cycles: {agent.sleep_cycles} | Unlocked achievements: {len(agent.unlocked_achievements)} | "
            f"Saved highlight clips: {len(recorder.saved_files)}"
        )
        if agent.unlocked_achievements:
            print("Achievements:", ", ".join(sorted(agent.unlocked_achievements)))


if __name__ == "__main__":
    cli_args = parse_args()
    merged_cfg = merge_config(cli_args)
    train(merged_cfg, resume=not cli_args.no_resume)
