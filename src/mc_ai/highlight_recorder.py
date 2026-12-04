"""Automatic highlight MP4 clip recorder triggered on first-time Minecraft achievements."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Set

import imageio.v2 as imageio
import numpy as np


def _sanitize_filename(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")


@dataclass
class _PendingClip:
    achievement_key: str
    step: int
    frames: List[np.ndarray] = field(default_factory=list)
    remaining_post_frames: int = 75


class AchievementHighlightRecorder:
    """Maintains a rolling pre-event ring buffer and saves editing-ready MP4 clips ONLY on first achievements.

    When a new achievement (e.g., `mine_block:oak_log`, `pickup:oak_log`, `craft_item:wooden_pickaxe`)
    occurs for the first time, it captures:
      [pre_frames before event] + [achievement moment] + [post_frames after event]
    and writes `videos/<run_name>/achievements/step_XXXXXXX_<achievement>.mp4`.
    """

    def __init__(
        self,
        output_dir: Path,
        fps: int = 15,
        pre_frames: int = 90,
        post_frames: int = 75,
        recorded_achievements: Set[str] | None = None,
    ):
        self.output_dir = output_dir
        self.fps = int(fps)
        self.pre_frames = max(1, int(pre_frames))
        self.post_frames = max(1, int(post_frames))
        self._ring: deque[np.ndarray] = deque(maxlen=self.pre_frames)
        self._pending: List[_PendingClip] = []
        self.recorded_achievements: Set[str] = set(recorded_achievements or set())
        self.saved_files: List[Path] = []

    def push_frame(self, frame_rgb: np.ndarray) -> List[Path]:
        """Push the latest HUD frame and finalize any completed highlight clips."""
        self._ring.append(frame_rgb)
        finished_paths: List[Path] = []

        still_pending: List[_PendingClip] = []
        for clip in self._pending:
            clip.frames.append(frame_rgb)
            clip.remaining_post_frames -= 1
            if clip.remaining_post_frames <= 0:
                path = self._write_clip(clip)
                finished_paths.append(path)
            else:
                still_pending.append(clip)
        self._pending = still_pending
        return finished_paths

    def trigger(self, achievement_key: str, global_step: int) -> bool:
        """Trigger a highlight clip if this achievement has not been recorded yet."""
        if achievement_key in self.recorded_achievements:
            return False
        self.recorded_achievements.add(achievement_key)
        clip = _PendingClip(
            achievement_key=achievement_key,
            step=int(global_step),
            frames=list(self._ring),
            remaining_post_frames=self.post_frames,
        )
        self._pending.append(clip)
        return True

    def flush(self) -> List[Path]:
        """Save any in-progress highlight clips on shutdown so nothing is lost."""
        finished: List[Path] = []
        for clip in self._pending:
            if clip.frames:
                finished.append(self._write_clip(clip))
        self._pending.clear()
        return finished

    def _write_clip(self, clip: _PendingClip) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        safe_name = _sanitize_filename(clip.achievement_key.replace(":", "_"))
        out_path = self.output_dir / f"step_{clip.step:07d}_{safe_name}.mp4"
        with imageio.get_writer(str(out_path), fps=self.fps, codec="libx264", quality=8) as writer:
            for frame in clip.frames:
                writer.append_data(frame)
        self.saved_files.append(out_path)
        print(
            f"[HIGHLIGHT SAVED] {clip.achievement_key} ({len(clip.frames)} frames) -> {out_path}",
            flush=True,
        )
        return out_path
