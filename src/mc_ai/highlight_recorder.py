"""Asynchronous FHD (1920x1080) 60fps clean-gameplay highlight recorder for first-time achievements."""

from __future__ import annotations

import re
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np


def _sanitize_filename(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")


@dataclass
class _PendingClip:
    achievement_key: str
    step: int
    frames: List[np.ndarray] = field(default_factory=list)
    remaining_post_frames: int = 120


class AchievementHighlightRecorder:
    """In-worker rolling ring buffer that saves clean FHD 60fps MP4 clips ONLY on first achievements.

    - Stores raw clean gameplay frames (no HUD overlays) in RAM only; unused frames are discarded
      automatically and never written to disk.
    - On first achievement trigger, captures [pre_ticks] + [post_ticks] and encodes asynchronously
      in a background thread to exact 1920x1080 @ 60fps (H.264 yuv420p, CRF 18) for Premiere/DaVinci.
    """

    def __init__(
        self,
        output_dir: Path,
        target_resolution: Tuple[int, int] = (1920, 1080),  # (width, height)
        source_tick_fps: int = 20,
        output_fps: int = 60,
        pre_ticks: int = 160,    # ~8s before achievement at 20 ticks/s
        post_ticks: int = 120,   # ~6s after achievement at 20 ticks/s
        recorded_achievements: Optional[Set[str]] = None,
    ):
        self.output_dir = Path(output_dir)
        self.target_w, self.target_h = int(target_resolution[0]), int(target_resolution[1])
        self.source_tick_fps = max(1, int(source_tick_fps))
        self.output_fps = max(self.source_tick_fps, int(output_fps))
        self.frame_repeat = max(1, int(round(self.output_fps / self.source_tick_fps)))
        self.pre_ticks = max(1, int(pre_ticks))
        self.post_ticks = max(1, int(post_ticks))

        self._ring: deque[np.ndarray] = deque(maxlen=self.pre_ticks)
        self._pending: List[_PendingClip] = []
        self._threads: List[threading.Thread] = []
        self.recorded_achievements: Set[str] = set(recorded_achievements or set())
        self.saved_files: List[str] = []
        self._lock = threading.Lock()

    @property
    def is_recording(self) -> bool:
        return len(self._pending) > 0

    def push_tick_frame(self, raw_rgb: np.ndarray) -> None:
        """Store one clean Minecraft tick frame in RAM ring buffer and advance any active clips."""
        if raw_rgb is None:
            return
        frame = raw_rgb.copy()
        self._ring.append(frame)

        if not self._pending:
            return

        still_pending: List[_PendingClip] = []
        for clip in self._pending:
            clip.frames.append(frame)
            clip.remaining_post_frames -= 1
            if clip.remaining_post_frames <= 0:
                self._spawn_encoder(clip)
            else:
                still_pending.append(clip)
        self._pending = still_pending

    def trigger(self, achievement_key: str, global_step: int) -> bool:
        """Trigger a clean FHD 60fps clip capture if this achievement was not recorded before."""
        if achievement_key in self.recorded_achievements:
            return False
        self.recorded_achievements.add(achievement_key)
        clip = _PendingClip(
            achievement_key=achievement_key,
            step=int(global_step),
            frames=list(self._ring),
            remaining_post_frames=self.post_ticks,
        )
        self._pending.append(clip)
        return True

    def flush(self) -> List[str]:
        """Finalize any active clips and wait for background FFmpeg threads before exit."""
        for clip in self._pending:
            if clip.frames:
                self._spawn_encoder(clip)
        self._pending.clear()

        for t in self._threads:
            t.join(timeout=60)
        self._threads.clear()
        with self._lock:
            return list(self.saved_files)

    def _spawn_encoder(self, clip: _PendingClip) -> None:
        # Clean up finished threads
        self._threads = [t for t in self._threads if t.is_alive()]
        thread = threading.Thread(target=self._encode_clip, args=(clip,), daemon=False)
        thread.start()
        self._threads.append(thread)

    def _encode_clip(self, clip: _PendingClip) -> None:
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            safe_name = _sanitize_filename(clip.achievement_key.replace(":", "_"))
            out_path = self.output_dir / f"step_{clip.step:07d}_{safe_name}_1080p60.mp4"

            with imageio.get_writer(
                str(out_path),
                fps=self.output_fps,
                codec="libx264",
                pixelformat="yuv420p",
                macro_block_size=8,
                ffmpeg_params=["-crf", "18", "-preset", "fast", "-movflags", "+faststart"],
            ) as writer:
                for raw in clip.frames:
                    if raw.shape[1] != self.target_w or raw.shape[0] != self.target_h:
                        out_frame = cv2.resize(raw, (self.target_w, self.target_h), interpolation=cv2.INTER_LANCZOS4)
                    else:
                        out_frame = raw
                    for _ in range(self.frame_repeat):
                        writer.append_data(out_frame)

            size_mb = out_path.stat().st_size / (1024 * 1024)
            with self._lock:
                self.saved_files.append(str(out_path))
            print(
                f"  [FHD 60fps CLIP SAVED] {clip.achievement_key} "
                f"({len(clip.frames)} ticks -> {len(clip.frames) * self.frame_repeat} frames @ {self.output_fps}fps, "
                f"{size_mb:.2f} MB) -> {out_path}",
                flush=True,
            )
        except Exception as exc:
            print(f"  [FHD CLIP ERROR] {clip.achievement_key}: {exc}", flush=True)
