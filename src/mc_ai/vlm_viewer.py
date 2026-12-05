"""Korean-font live viewer for the VLM intelligent Minecraft explorer (OpenCV window + browser MJPEG)."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mc_ai.live_viewer import _MJPEGServer


def _load_korean_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            r"C:\Windows\Fonts\malgunbd.ttf",
            r"C:\Windows\Fonts\malgun.ttf",
            r"C:\Windows\Fonts\gulim.ttc",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\malgun.ttf",
            r"C:\Windows\Fonts\malgunbd.ttf",
            r"C:\Windows\Fonts\gulim.ttc",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


class VLMLiveViewer:
    """Displays 16:9 Minecraft gameplay + crisp Korean real-time AI thought subtitles & survival status."""

    WIDTH = 960
    VIDEO_H = 540
    HUD_H = 212
    TOTAL_H = VIDEO_H + HUD_H  # 752 (divisible by 16)

    def __init__(
        self,
        enable_window: bool = True,
        web_port: int = 8080,
        window_name: str = "Minecraft Self-Learning AI (Intelligent VLM Live)",
    ):
        self.enable_window = bool(enable_window)
        self.window_name = window_name
        self._window_open = False
        self._web_server: Optional[_MJPEGServer] = None

        self.font_title = _load_korean_font(17, bold=True)
        self.font_body = _load_korean_font(16, bold=False)
        self.font_small = _load_korean_font(14, bold=False)

        if self.enable_window:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, self.WIDTH, self.TOTAL_H)
            self._window_open = True

        if web_port and web_port > 0:
            self._web_server = _MJPEGServer(web_port)
            self._web_server.start()
            print(f"[LIVE WEB] Open http://127.0.0.1:{web_port} in your browser to watch with Korean AI subtitles!")

    @property
    def active(self) -> bool:
        return self._window_open or self._web_server is not None

    def compose(
        self,
        raw_rgb: np.ndarray,
        turn: int,
        hp: float,
        food: float,
        mined: int,
        picked: int,
        achievements: int,
        clips_saved: int,
        memories: int,
        goal: str,
        action: str,
        observation: str,
        thought: str,
        latest_memory: str,
        latency_sec: float = 0.0,
        is_recording_clip: bool = False,
        status_banner: str = "",
    ) -> np.ndarray:
        vid = cv2.resize(raw_rgb, (self.WIDTH, self.VIDEO_H), interpolation=cv2.INTER_AREA)
        canvas = np.full((self.TOTAL_H, self.WIDTH, 3), 18, dtype=np.uint8)
        canvas[: self.VIDEO_H, :, :] = vid

        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)

        # Top status strip
        draw.rectangle([(0, 0), (self.WIDTH, 32)], fill=(14, 16, 22))
        top_text = (
            f"턴 #{turn}  |  체력 {hp:.1f}/20  허기 {food:.0f}  |  "
            f"채굴 {mined}  획득 {picked}  업적 {achievements}  |  "
            f"기억 {memories}개  1080p클립 {clips_saved}개  ({latency_sec:.1f}s)"
        )
        draw.text((12, 6), top_text, font=self.font_small, fill=(235, 240, 245))

        if is_recording_clip:
            draw.rectangle([(self.WIDTH - 134, 38), (self.WIDTH - 10, 66)], fill=(130, 20, 20), outline=(255, 90, 90))
            draw.ellipse([(self.WIDTH - 124, 46), (self.WIDTH - 112, 58)], fill=(255, 60, 60))
            draw.text((self.WIDTH - 105, 42), "FHD REC", font=self.font_title, fill=(255, 255, 255))

        if status_banner:
            draw.rectangle([(180, 240), (780, 294)], fill=(18, 26, 54), outline=(100, 210, 255), width=2)
            draw.text((204, 256), status_banner, font=self.font_title, fill=(140, 235, 255))

        # Bottom Korean thought & memory subtitle panel
        y0 = self.VIDEO_H
        draw.line([(0, y0), (self.WIDTH, y0)], fill=(70, 80, 100), width=2)

        header = f"[목표] {goal}    |    [행동] {action}"
        draw.text((16, y0 + 10), header, font=self.font_title, fill=(120, 230, 255))
        draw.text((self.WIDTH - 200, y0 + 12), "[Q] 창 숨기기 (계속 실행)", font=self.font_small, fill=(160, 165, 175))

        obs_line = f"[관찰] {observation}"
        draw.text((16, y0 + 40), obs_line[:68], font=self.font_body, fill=(225, 230, 235))

        thought_wrapped = textwrap.wrap(f"[생각] {thought}", width=58)[:2]
        ty = y0 + 68
        for line in thought_wrapped:
            draw.text((16, ty), line, font=self.font_body, fill=(255, 238, 150))
            ty += 26

        draw.line([(16, y0 + 128), (self.WIDTH - 16, y0 + 128)], fill=(45, 50, 60), width=1)
        mem_text = latest_memory if latest_memory else "(아직 스스로 기록한 세계의 법칙이 없습니다)"
        mem_wrapped = textwrap.wrap(f"[최근 기억 일지] {mem_text}", width=64)[:2]
        my = y0 + 138
        for line in mem_wrapped:
            draw.text((16, my), line, font=self.font_small, fill=(155, 240, 180))
            my += 24

        return np.asarray(img, dtype=np.uint8)

    def show_rgb(self, frame_rgb: np.ndarray) -> None:
        if not self.active:
            return
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        if self._web_server is not None:
            self._web_server.update_bgr(bgr)
        if self._window_open:
            try:
                if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    self._window_open = False
                    return
                cv2.imshow(self.window_name, bgr)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    cv2.destroyWindow(self.window_name)
                    self._window_open = False
                    print("[LIVE VIEW] Window closed by user (AI continues playing).")
            except cv2.error:
                self._window_open = False

    def close(self) -> None:
        if self._window_open:
            try:
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                pass
            self._window_open = False
        if self._web_server is not None:
            self._web_server.close()
            self._web_server = None
