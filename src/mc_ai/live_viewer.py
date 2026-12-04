"""Real-time gameplay & AI curiosity HUD viewer (OpenCV window + optional browser MJPEG stream)."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import cv2
import numpy as np


def compose_hud_frame(
    pov_64: np.ndarray,
    raw_pov: Optional[np.ndarray] = None,
    episode: int = 0,
    step: int = 0,
    total_steps: int = 0,
    action_name: str = "-",
    curiosity_raw: float = 0.0,
    curiosity_norm: float = 0.0,
    displacement: float = 0.0,
    epsilon: float = 0.0,
    sleep_cycles: int = 0,
    blocks_mined: int = 0,
    items_picked: int = 0,
    unique_discoveries: int = 0,
    num_envs: int = 1,
    pitch: float = 0.0,
    status_banner: str = "",
) -> np.ndarray:
    """Compose an RGB HUD dashboard frame (width=512, height=344).

    Top half: [256x256 3D Render | 256x256 AI 64x64 Input (4x nearest)]
    Bottom HUD: Episode/Step/Action/Displacement + live Curiosity meter bar.
    """
    ai_view = np.repeat(np.repeat(pov_64, 4, axis=0), 4, axis=1)
    if raw_pov is not None and raw_pov.shape == ai_view.shape:
        left_view = raw_pov
    elif raw_pov is not None:
        left_view = cv2.resize(raw_pov, (256, 256), interpolation=cv2.INTER_AREA)
    else:
        left_view = ai_view

    # Convert to BGR for OpenCV drawing, then return RGB at the end
    top_rgb = np.concatenate([left_view, ai_view], axis=1)
    top_bgr = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR)

    # Subtle panel labels and divider
    cv2.line(top_bgr, (256, 0), (256, 255), (60, 60, 60), 1)
    cv2.rectangle(top_bgr, (4, 4), (168, 24), (15, 15, 15), -1)
    cv2.putText(top_bgr, "3D View (256x256)", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.rectangle(top_bgr, (260, 4), (424, 24), (15, 15, 15), -1)
    cv2.putText(top_bgr, "AI Input (64x64)", (266, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 235, 255), 1, cv2.LINE_AA)

    if status_banner:
        cv2.rectangle(top_bgr, (36, 108), (476, 148), (20, 20, 50), -1)
        cv2.rectangle(top_bgr, (36, 108), (476, 148), (90, 180, 255), 1)
        cv2.putText(
            top_bgr,
            status_banner,
            (52, 134),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 235, 130),
            1,
            cv2.LINE_AA,
        )

    hud = np.full((112, 512, 3), 22, dtype=np.uint8)
    line1 = f"Life #{episode:<3d} | Step {step}/{total_steps} | Env x{num_envs} | Act: {action_name:<12s}"
    line2 = f"Mined: {blocks_mined:3d} | Picked: {items_picked:3d} | Achv: {unique_discoveries:2d} | Disp: {displacement:5.1f}m | Pitch: {pitch:+4.0f}"
    line3 = f"Curiosity: {curiosity_raw:.4f} (norm {curiosity_norm:.2f}) | Eps: {epsilon:.2f} | Sleep#{sleep_cycles}"
    cv2.putText(hud, line1, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(hud, line2, (10, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (160, 245, 175), 1, cv2.LINE_AA)
    cv2.putText(hud, line3, (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (170, 225, 255), 1, cv2.LINE_AA)

    # Live curiosity bar (0.0 ~ 3.0 normalized range)
    bar_x, bar_y, bar_w, bar_h = 10, 74, 492, 18
    cv2.rectangle(hud, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (48, 48, 48), -1)
    fill_ratio = min(max(curiosity_norm / 3.0, 0.0), 1.0)
    fill_w = int(bar_w * fill_ratio)
    bar_color = (70, 210, 120) if fill_ratio < 0.6 else (50, 180, 255)
    if fill_w > 0:
        cv2.rectangle(hud, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)
    cv2.rectangle(hud, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (110, 110, 110), 1)
    cv2.putText(hud, "Curiosity Signal  [Press Q to hide window]", (16, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (245, 245, 245), 1, cv2.LINE_AA)

    canvas_bgr = np.concatenate([top_bgr, hud], axis=0)
    return cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)


class _MJPEGServer:
    """Lightweight stdlib HTTP server streaming the live HUD frame to a web browser."""

    def __init__(self, port: int):
        self.port = int(port)
        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def update_bgr(self, frame_bgr: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok:
            with self._lock:
                self._latest_jpeg = buf.tobytes()

    def get_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def start(self) -> None:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_GET(self):
                if self.path == "/" or self.path == "/index.html":
                    html = (
                        b"<html><head><title>Minecraft AI Live</title>"
                        b"<style>body{background:#111;color:#eee;font-family:sans-serif;text-align:center;margin:20px;}"
                        b"img{border:2px solid #444;max-width:95vw;height:auto;}</style></head>"
                        b"<body><h2>Minecraft 64x64 Self-Learning AI - Live View</h2>"
                        b"<img src='/stream.mjpg'/></body></html>"
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                elif self.path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                    self.end_headers()
                    try:
                        import time

                        while True:
                            jpg = parent.get_jpeg()
                            if jpg is not None:
                                self.wfile.write(b"--FRAME\r\n")
                                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                                self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                                self.wfile.write(jpg)
                                self.wfile.write(b"\r\n")
                            time.sleep(0.05)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                else:
                    self.send_error(404)

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class LiveMonitorViewer:
    """Manages an interactive OpenCV preview window and/or local browser MJPEG stream."""

    def __init__(
        self,
        enable_window: bool = True,
        web_port: int = 0,
        window_name: str = "Minecraft 64x64 Self-Learning AI (Live)",
        display_scale: float = 1.5,
    ):
        self.enable_window = bool(enable_window)
        self.window_name = window_name
        self.display_scale = display_scale
        self._window_open = False
        self._web_server: Optional[_MJPEGServer] = None

        if self.enable_window:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, int(512 * display_scale), int(368 * display_scale))
            self._window_open = True

        if web_port and web_port > 0:
            self._web_server = _MJPEGServer(web_port)
            self._web_server.start()
            print(f"[LIVE WEB] Open http://127.0.0.1:{web_port} in your browser to watch live!")

    @property
    def active(self) -> bool:
        return self._window_open or self._web_server is not None

    def show_rgb(self, frame_rgb: np.ndarray) -> None:
        if not self.active:
            return
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        if self._web_server is not None:
            self._web_server.update_bgr(frame_bgr)

        if self._window_open:
            try:
                if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    self._window_open = False
                    return
                cv2.imshow(self.window_name, frame_bgr)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    cv2.destroyWindow(self.window_name)
                    self._window_open = False
                    print("[LIVE VIEW] Window closed by user (training continues).")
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
