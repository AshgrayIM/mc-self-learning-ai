"""Asynchronous FHD (1920x1080) 60fps clean-gameplay highlight recorder (30s pre + 30s post, JPEG Q=95 RAM buffer)."""

from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np


def _sanitize_filename(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")


@dataclass
class _PendingClip:
    event_key: str
    category: str
    label: str
    step: int
    frames_jpeg: List[bytes] = field(default_factory=list)
    remaining_post_frames: int = 600
    metadata: Dict[str, Any] = field(default_factory=dict)


class AchievementHighlightRecorder:
    """In-worker rolling ring buffer saving clean FHD 60fps MP4 clips (default 30s pre + 30s post).

    - Compresses buffered 1080p frames in RAM as visually lossless JPEG (quality=95, ~200 KB/frame)
      so a full 30-second (600-tick) rolling buffer uses only ~120 MB RAM instead of 3.7 GB.
    - Unused scenes cycle out of RAM automatically and are NEVER written to disk.
    - On trigger, encodes asynchronously to exact 1920x1080 @ 60fps (H.264 yuv420p, CRF 18).
    """

    def __init__(
        self,
        output_dir: Path,
        target_resolution: Tuple[int, int] = (1920, 1080),
        source_tick_fps: int = 20,
        output_fps: int = 60,
        pre_ticks: int = 600,    # 30s before event at 20 ticks/s
        post_ticks: int = 600,   # 30s after event at 20 ticks/s
        jpeg_quality: int = 95,
        recorded_achievements: Optional[Set[str]] = None,
    ):
        self.output_dir = Path(output_dir)
        self.target_w, self.target_h = int(target_resolution[0]), int(target_resolution[1])
        self.source_tick_fps = max(1, int(source_tick_fps))
        self.output_fps = max(self.source_tick_fps, int(output_fps))
        self.frame_repeat = max(1, int(round(self.output_fps / self.source_tick_fps)))
        self.pre_ticks = max(1, int(pre_ticks))
        self.post_ticks = max(1, int(post_ticks))
        self.jpeg_quality = int(jpeg_quality)

        self._ring: deque[bytes] = deque(maxlen=self.pre_ticks)
        self._pending: List[_PendingClip] = []
        self._threads: List[threading.Thread] = []
        self.recorded_achievements: Set[str] = set(recorded_achievements or set())
        self.saved_files: List[str] = []
        self._lock = threading.Lock()

    @property
    def is_recording(self) -> bool:
        return len(self._pending) > 0

    def push_tick_frame(self, raw_rgb: np.ndarray) -> None:
        """Compress one clean Minecraft tick frame to JPEG Q=95 in RAM and advance active clips."""
        if raw_rgb is None:
            return
        bgr = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return
        jpg_bytes = buf.tobytes()
        self._ring.append(jpg_bytes)

        if not self._pending:
            return

        still_pending: List[_PendingClip] = []
        for clip in self._pending:
            clip.frames_jpeg.append(jpg_bytes)
            clip.remaining_post_frames -= 1
            if clip.remaining_post_frames <= 0:
                self._spawn_encoder(clip)
            else:
                still_pending.append(clip)
        self._pending = still_pending

    def trigger(
        self,
        achievement_key: str,
        global_step: int,
        category: str = "highlight",
        label: Optional[str] = None,
        post_ticks_override: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Trigger a clean FHD 60fps clip capture if this event key was not recorded before."""
        if achievement_key in self.recorded_achievements:
            return False
        self.recorded_achievements.add(achievement_key)
        clip = _PendingClip(
            event_key=achievement_key,
            category=category,
            label=label or achievement_key,
            step=int(global_step),
            frames_jpeg=list(self._ring),
            remaining_post_frames=post_ticks_override if post_ticks_override is not None else self.post_ticks,
            metadata=dict(metadata or {}),
        )
        self._pending.append(clip)
        return True

    def flush(self) -> List[str]:
        """Finalize any active clips and wait for background FFmpeg threads before exit."""
        for clip in self._pending:
            if clip.frames_jpeg:
                self._spawn_encoder(clip)
        self._pending.clear()

        for t in self._threads:
            t.join(timeout=120)
        self._threads.clear()
        with self._lock:
            return list(self.saved_files)

    def _spawn_encoder(self, clip: _PendingClip) -> None:
        self._threads = [t for t in self._threads if t.is_alive()]
        thread = threading.Thread(target=self._encode_clip, args=(clip,), daemon=False)
        thread.start()
        self._threads.append(thread)

    def _encode_clip(self, clip: _PendingClip) -> None:
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            safe_cat = _sanitize_filename(clip.category)
            safe_label = _sanitize_filename(clip.label.replace(":", "_"))
            out_path = self.output_dir / f"step_{clip.step:07d}_{safe_cat}_{safe_label}_1080p60.mp4"

            with imageio.get_writer(
                str(out_path),
                fps=self.output_fps,
                codec="libx264",
                pixelformat="yuv420p",
                macro_block_size=8,
                ffmpeg_params=["-crf", "18", "-preset", "fast", "-movflags", "+faststart"],
            ) as writer:
                for jpg_bytes in clip.frames_jpeg:
                    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    if rgb.shape[1] != self.target_w or rgb.shape[0] != self.target_h:
                        rgb = cv2.resize(rgb, (self.target_w, self.target_h), interpolation=cv2.INTER_LANCZOS4)
                    for _ in range(self.frame_repeat):
                        writer.append_data(rgb)

            size_mb = out_path.stat().st_size / (1024 * 1024)
            out_frames = len(clip.frames_jpeg) * self.frame_repeat
            manifest_entry = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "step": clip.step,
                "category": clip.category,
                "event_key": clip.event_key,
                "label": clip.label,
                "file": out_path.name,
                "resolution": f"{self.target_w}x{self.target_h}",
                "fps": self.output_fps,
                "duration_sec": round(out_frames / max(self.output_fps, 1), 2),
                "size_mb": round(size_mb, 2),
                **clip.metadata,
            }
            with self._lock:
                self.saved_files.append(str(out_path))
                manifest_path = self.output_dir / "clip_manifest.jsonl"
                with manifest_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(manifest_entry, ensure_ascii=False) + "\n")

            print(
                f"  [FHD 60fps CLIP SAVED] [{clip.category}] {clip.label} "
                f"({len(clip.frames_jpeg)} ticks -> {out_frames} frames @ {self.output_fps}fps, "
                f"{round(out_frames / max(self.output_fps, 1), 1)}s, {size_mb:.2f} MB) -> {out_path.name}",
                flush=True,
            )
        except Exception as exc:
            print(f"  [FHD CLIP ERROR] {clip.event_key}: {exc}", flush=True)
