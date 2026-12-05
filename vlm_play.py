"""Intelligent Blank-Slate Minecraft Explorer powered by Local VLM (Ollama Qwen2.5-VL).

Features:
- Continuous World (1920x1080, GuiScale=3.0, mob spawning + day/night)
- Local GPU VLM brain (no Minecraft walkthrough given; reasons purely from 1st-person vision + own memory)
- Persistent Self-Learning Survival Journal (`memory/<run_name>/journal.md` & `thoughts.jsonl`) + Sleep Reflection
- Crisp Korean real-time thought subtitle dashboard (`VLMLiveViewer` + browser `http://127.0.0.1:8080`)
- Automatic 60s (30s pre + 30s post) clean FHD 60fps YouTube highlight clips with AI thoughts in `clip_manifest.jsonl`
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import minerl  # noqa: E402, F401
from mc_ai.clip_triggers import YouTubeClipTriggerEngine  # noqa: E402
from mc_ai.env_spec import PROGRESS_ENV_ID, make_exploration_env  # noqa: E402
from mc_ai.highlight_recorder import AchievementHighlightRecorder  # noqa: E402
from mc_ai.progression import ProgressionRewardTracker  # noqa: E402
from mc_ai.vlm_actions import VLMActionExecutor  # noqa: E402
from mc_ai.vlm_brain import SelfLearningMemoryJournal, VLMBrain, VLMDecision  # noqa: E402
from mc_ai.vlm_viewer import VLMLiveViewer  # noqa: E402


def get_resize_wrapper(env):
    cur = env
    while cur is not None:
        if hasattr(cur, "last_raw_pov"):
            return cur
        cur = getattr(cur, "env", None)
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Local VLM Intelligent Minecraft Explorer")
    parser.add_argument("--run-name", default="vlm_main", help="Run name (memory/, videos/)")
    parser.add_argument("--model", default="qwen2.5vl:7b", help="Local Ollama multimodal model name")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434", help="Ollama server URL")
    parser.add_argument("--max-turns", type=int, default=0, help="Max VLM decision turns (0 = infinite until Ctrl+C)")
    parser.add_argument("--sleep-every-turns", type=int, default=25, help="Consolidate memory journal every N turns")
    parser.add_argument("--width", type=int, default=1920, help="Minecraft window width (default 1920)")
    parser.add_argument("--height", type=int, default=1080, help="Minecraft window height (default 1080)")
    parser.add_argument("--gui-scale", type=float, default=3.0, help="Minecraft in-game HUD scale")
    parser.add_argument("--pre-sec", type=int, default=30, help="Highlight clip seconds before event (default 30s)")
    parser.add_argument("--post-sec", type=int, default=30, help="Highlight clip seconds after event (default 30s)")
    parser.add_argument("--live-port", type=int, default=8080, help="Browser live stream port (0 to disable)")
    parser.add_argument("--no-window", action="store_true", help="Disable desktop preview window (web stream still works)")
    parser.add_argument("--no-realtime", action="store_true", help="Run action ticks faster than 1x speed")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh journal instead of resuming")
    return parser.parse_args()


def extract_xyz(obs: dict) -> tuple[float, float, float]:
    loc = obs.get("location_stats", {})
    if not isinstance(loc, dict):
        return 0.0, 0.0, 0.0
    return float(loc.get("xpos", 0.0)), float(loc.get("ypos", 0.0)), float(loc.get("zpos", 0.0))


def run_vlm_explorer(args: argparse.Namespace) -> None:
    memory_dir = PROJECT_ROOT / "memory" / args.run_name
    clips_dir = PROJECT_ROOT / "videos" / args.run_name / "achievements"

    brain = VLMBrain(model=args.model, ollama_url=args.ollama_url)
    print(f"=== Intelligent Blank-Slate Minecraft Explorer ({args.run_name}) ===")
    print(f"Checking Ollama model '{args.model}' at {args.ollama_url}...", flush=True)
    brain.check_ready()
    print(f"Local VLM Ready: {args.model}")

    journal = SelfLearningMemoryJournal(memory_dir=memory_dir)
    if not args.no_resume and journal.load():
        print(
            f"[RESUME] Loaded journal ({journal.state_path}) | "
            f"turns={journal.turn_count}, rules={len(journal.long_term_rules)}, "
            f"achievements={len(journal.unlocked_achievements)}"
        )
    else:
        print("[INIT] Starting with a completely blank memory journal.")

    recorder = AchievementHighlightRecorder(
        output_dir=clips_dir,
        target_resolution=(args.width, args.height),
        source_tick_fps=20,
        output_fps=60,
        pre_ticks=args.pre_sec * 20,
        post_ticks=args.post_sec * 20,
        recorded_achievements=journal.recorded_clips,
    )
    clip_engine = YouTubeClipTriggerEngine(already_recorded=journal.recorded_clips)
    tracker = ProgressionRewardTracker()

    print(f"Memory Journal:  {journal.journal_md_path}")
    print(f"Thought Log:     {journal.thoughts_path}")
    print(f"1080p60 Clips:   {clips_dir} ({args.pre_sec}s pre + {args.post_sec}s post)")

    env = make_exploration_env(
        env_id=PROGRESS_ENV_ID,
        obs_size=64,
        render_resolution=(args.width, args.height),
        max_episode_steps=None,
        frame_stack=1,
        gui_scale=args.gui_scale,
    )
    resize_wrapper = get_resize_wrapper(env)
    executor = VLMActionExecutor(env, pitch_min=-45.0, pitch_max=55.0)

    print(f"Launching continuous Minecraft world ({args.width}x{args.height}, GuiScale={args.gui_scale}) + warming up GPU VLM in parallel...", flush=True)
    warmup_err: list[Exception] = []

    def _warmup_bg() -> None:
        try:
            dt = brain.warmup()
            print(f"GPU VLM warmed up in {dt:.1f}s (100% VRAM ready)!", flush=True)
        except Exception as exc:
            warmup_err.append(exc)

    warmup_thread = threading.Thread(target=_warmup_bg, daemon=True)
    warmup_thread.start()

    t0 = time.time()
    obs = env.reset()
    tracker.reset(obs)
    clip_engine.reset_life(obs)
    executor.update_pitch(obs)
    print(f"Minecraft world ready in {time.time() - t0:.1f}s! Waiting for VLM warmup if still loading...", flush=True)
    warmup_thread.join()
    if warmup_err:
        raise warmup_err[0]

    viewer: Optional[VLMLiveViewer] = None
    if not args.no_window or args.live_port > 0:
        viewer = VLMLiveViewer(enable_window=not args.no_window, web_port=args.live_port)

    current_decision = VLMDecision(
        observation="방금 낯선 블록 세계에 깨어났다.",
        thought="주변을 둘러보며 여기가 어떤 곳인지 파악해 보자.",
        goal="상황 파악",
        action="walk_forward",
        duration_sec=1.5,
    )
    banner_text = ""
    banner_turns = 0
    tick_interval = 0.05
    last_tick_perf = time.perf_counter()

    def _render_live(raw_rgb: Optional[np.ndarray], obs_cur: dict, banner: str = "") -> None:
        if viewer is None or not viewer.active or raw_rgb is None:
            return
        life = obs_cur.get("life_stats", {}) if isinstance(obs_cur.get("life_stats"), dict) else {}
        latest_mem = journal.long_term_rules[-1] if journal.long_term_rules else ""
        frame = viewer.compose(
            raw_rgb=raw_rgb,
            turn=journal.turn_count,
            hp=float(life.get("life", 20.0)),
            food=float(life.get("food", 20.0)),
            mined=tracker.blocks_mined_total,
            picked=tracker.items_picked_total,
            achievements=len(journal.unlocked_achievements),
            clips_saved=len(recorder.saved_files),
            memories=len(journal.long_term_rules),
            goal=current_decision.goal,
            action=f"{current_decision.action} ({current_decision.duration_sec:.1f}s)",
            observation=current_decision.observation,
            thought=current_decision.thought,
            latest_memory=latest_mem,
            latency_sec=current_decision.latency_sec,
            is_recording_clip=recorder.is_recording,
            status_banner=banner,
        )
        viewer.show_rgb(frame)

    if resize_wrapper is not None and resize_wrapper.last_raw_pov is not None:
        recorder.push_tick_frame(resize_wrapper.last_raw_pov)
        _render_live(resize_wrapper.last_raw_pov, obs)

    turns_this_session = 0
    try:
        while args.max_turns <= 0 or turns_this_session < args.max_turns:
            raw_now = resize_wrapper.last_raw_pov if resize_wrapper is not None else obs["pov"]
            life_stats = obs.get("life_stats", {}) if isinstance(obs.get("life_stats"), dict) else {}
            hp = float(life_stats.get("life", 20.0))
            food = float(life_stats.get("food", 20.0))
            loc = obs.get("location_stats", {}) if isinstance(obs.get("location_stats"), dict) else {}
            pitch = float(loc.get("pitch", 0.0))
            sun_bright = float(loc.get("sun_brightness", 1.0))
            x0, y0, z0 = extract_xyz(obs)

            status_text = (
                f"체력: {hp:.1f}/20, 허기: {food:.0f}/20, 시선 상하각도(pitch): {pitch:+.0f}도 "
                f"(-90=하늘, 0=정면, +90=땅), 주변 밝기: {sun_bright:.2f}, "
                f"누적 채굴: {tracker.blocks_mined_total}개, 획득 아이템: {tracker.items_picked_total}개, "
                f"스폰에서 최대 이동거리: {tracker.max_displacement:.1f}m"
            )

            # 1) Ask Local VLM Brain to observe & decide
            decision = brain.decide(raw_now, journal, status_text)
            current_decision = decision
            journal.turn_count += 1
            turns_this_session += 1

            added_mem = False
            if decision.new_memory:
                added_mem = journal.add_memory(decision.new_memory)

            print(
                f"\n[Turn #{journal.turn_count:04d} | {decision.latency_sec:.2f}s | HP {hp:.1f}] "
                f"목표: {decision.goal} -> 행동: {decision.action} ({decision.duration_sec:.1f}s)\n"
                f"  관찰: {decision.observation}\n"
                f"  생각: {decision.thought}"
                + (f"\n  [새 기억 기록] {decision.new_memory}" if added_mem else ""),
                flush=True,
            )

            # 2) Execute the chosen macro action tick-by-tick (recording clean 1080p frames every tick)
            last_tick_perf = time.perf_counter()

            def _on_tick(tick_obs: dict, act_name: str) -> None:
                nonlocal last_tick_perf
                raw_tick = resize_wrapper.last_raw_pov if resize_wrapper is not None else None
                if raw_tick is not None:
                    recorder.push_tick_frame(raw_tick)
                    _render_live(raw_tick, tick_obs, banner=banner_text if banner_turns > 0 else "")
                if not args.no_realtime:
                    now = time.perf_counter()
                    wait = tick_interval - (now - last_tick_perf)
                    if wait > 0:
                        time.sleep(wait)
                    last_tick_perf = time.perf_counter()

            next_obs, _, done, _, ticks_ran = executor.execute(
                decision.action,
                duration_sec=decision.duration_sec,
                on_tick=_on_tick,
            )
            journal.total_ticks += ticks_ran
            prog = tracker.step(next_obs)

            # 3) Compute concrete sensory feedback for next turn's memory
            x1, y1, z1 = extract_xyz(next_obs)
            moved_dist = math.hypot(x1 - x0, z1 - z0)
            next_life = next_obs.get("life_stats", {}) if isinstance(next_obs.get("life_stats"), dict) else {}
            hp_after = float(next_life.get("life", hp))
            hp_delta = hp_after - hp
            newly = prog.get("newly_discovered", [])

            for achv in newly:
                if achv not in journal.unlocked_achievements:
                    journal.unlocked_achievements.add(achv)
                    print(f"  *** [NEW ACHIEVEMENT #{len(journal.unlocked_achievements)}] {achv} ***", flush=True)

            # Evaluate YouTube-worthy clip triggers (using ticks//4 as pseudo-step scale for intro/milestones)
            pseudo_step = journal.total_ticks // 4
            clip_events = clip_engine.evaluate(next_obs, prog, done=done, global_step=pseudo_step)
            clip_meta = {
                "turn": journal.turn_count,
                "hp": round(hp_after, 1),
                "x": round(x1, 1),
                "z": round(z1, 1),
                "blocks_mined": int(prog["blocks_mined"]),
                "items_picked": int(prog["items_picked"]),
                "observation": decision.observation,
                "thought": decision.thought,
                "goal": decision.goal,
                "action": decision.action,
            }
            for ev in clip_events:
                post_override = 100 if ev.category == "death" else None
                if recorder.trigger(
                    ev.key,
                    pseudo_step,
                    category=ev.category,
                    label=ev.label,
                    post_ticks_override=post_override,
                    metadata=clip_meta,
                ):
                    journal.recorded_clips.add(ev.key)
                    banner_text = f"1080p60 클립 녹화: {ev.label}"
                    banner_turns = 2
                    print(f"  [FHD 60fps REC] Triggered '{ev.category}:{ev.label}' (30s pre + 30s post)...", flush=True)

            if banner_turns > 0:
                banner_turns -= 1

            outcome_parts = [f"이동 {moved_dist:.1f}m"]
            if newly:
                outcome_parts.append(f"새 발견: {', '.join(newly)}")
            if hp_delta <= -1.0:
                outcome_parts.append(f"체력 감소({hp_delta:+.1f} -> {hp_after:.1f})")
            if done:
                outcome_parts.append("사망함!")
            elif moved_dist < 0.3 and decision.action in ("walk_forward", "sprint_forward", "jump_forward"):
                outcome_parts.append("앞이 막혀 이동 못함")

            exp_line = f"턴#{journal.turn_count} [{decision.action}] -> " + ", ".join(outcome_parts)
            journal.add_experience(exp_line)
            journal.log_thought(
                decision,
                {
                    "moved_m": round(moved_dist, 2),
                    "hp": round(hp_after, 1),
                    "blocks_mined": int(prog["blocks_mined"]),
                    "items_picked": int(prog["items_picked"]),
                    "newly_discovered": newly,
                    "done": done,
                },
            )
            journal.save()

            # 4) Periodic Sleep Reflection (compress & consolidate long-term memory journal)
            if args.sleep_every_turns > 0 and (journal.turn_count % args.sleep_every_turns == 0):
                print(f"\n[SLEEP REFLECTION #{journal.sleep_cycles + 1}] AI가 기억 일지를 복습·정리하는 중...", flush=True)
                raw_sleep = resize_wrapper.last_raw_pov if resize_wrapper is not None else None
                _render_live(raw_sleep, next_obs, banner="수면 단계: 스스로 배운 기억을 정리하는 중...")
                rules = brain.sleep_reflect(journal)
                print(f"[SLEEP COMPLETE] 핵심 장기 기억 {len(rules)}개 정리 완료 -> {journal.journal_md_path}", flush=True)

            if done:
                print(f"\n[RESPAWN] 턴 #{journal.turn_count}에서 사망! 기억은 유지한 채 다시 깨어납니다...", flush=True)
                obs = env.reset()
                tracker.reset(obs)
                clip_engine.reset_life(obs)
                executor.update_pitch(obs)
            else:
                obs = next_obs

    except KeyboardInterrupt:
        print("\n[INTERRUPT] Gracefully saving journal and flushing 1080p60 highlight clips...")
    finally:
        journal.save()
        if viewer is not None:
            viewer.close()
        saved = recorder.flush()
        env.close()
        print(
            f"=== VLM Explorer Session Finished ===\n"
            f"Journal saved: {journal.journal_md_path}\n"
            f"Total turns: {journal.turn_count} (+{turns_this_session} this session) | "
            f"Memories: {len(journal.long_term_rules)} | Achievements: {len(journal.unlocked_achievements)} | "
            f"1080p60 Clips saved: {len(saved)}"
        )


if __name__ == "__main__":
    run_vlm_explorer(parse_args())
