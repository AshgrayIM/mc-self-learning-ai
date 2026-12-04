"""Real-time 2x2 Multi-World Gameplay & AI Curiosity HUD Viewer (OpenCV window + browser MJPEG stream)."""

from __future__ import annotations

import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

import cv2
import numpy as np


def _draw_tile(
    tile_rgb: np.ndarray,
    worker_idx: int,
    info: Dict[str, Any],
    is_fhd_worker: bool = False,
    is_recording: bool = False,
) -> np.ndarray:
    """Render a 256x256 BGR worker tile with minimal non-intrusive status tag."""
    if tile_rgb.shape[0] != 256 or tile_rgb.shape[1] != 256:
        tile_rgb = cv2.resize(tile_rgb, (256, 256), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2BGR)

    act = str(info.get("action_name", "-"))
    mined = int(info.get("blocks_mined", 0))
    disp = float(info.get("max_displacement", 0.0))
    tag = f"W{worker_idx}" + (" [FHD]" if is_fhd_worker else "") + f" | M:{mined} | {disp:.0f}m | {act}"

    cv2.rectangle(bgr, (0, 0), (256, 22), (16, 16, 16), -1)
    cv2.putText(bgr, tag[:36], (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (235, 235, 235), 1, cv2.LINE_AA)

    if is_recording:
        cv2.rectangle(bgr, (162, 24), (252, 44), (20, 20, 120), -1)
        cv2.circle(bgr, (172, 34), 4, (40, 40, 255), -1)
        cv2.putText(bgr, "FHD REC", (181, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.rectangle(bgr, (0, 0), (255, 255), (55, 55, 55), 1)
    return bgr


def compose_multiview_hud_frame(
    preview_povs: np.ndarray,
    w0_pov_64: np.ndarray,
    worker_infos: List[Dict[str, Any]],
    step: int = 0,
    total_steps: int = 0,
    sps: float = 0.0,
    curiosity_raw: float = 0.0,
    curiosity_norm: float = 0.0,
    epsilon: float = 0.0,
    sleep_cycles: int = 0,
    total_achievements: int = 0,
    clips_saved: int = 0,
    last_achievement: str = "-",
    fhd_enabled: bool = True,
    status_banner: str = "",
) -> np.ndarray:
    """Compose a 768x512 RGB dashboard:
    - Left (512x512): 2x2 grid of up to 4 parallel Minecraft worlds (or 1x1 upscaled for N=1)
    - Right Top (256x256): Worker 0's 64x64 AI Vision Input (4x nearest)
    - Right Bottom (256x256): Live Telemetry & Curiosity Gauge HUD
    """
    n = preview_povs.shape[0]
    if n == 1:
        info0 = worker_infos[0] if worker_infos else {}
        tile0 = _draw_tile(
            preview_povs[0],
            0,
            info0,
            is_fhd_worker=fhd_enabled,
            is_recording=bool(info0.get("is_recording_clip", False)),
        )
        left_bgr = cv2.resize(tile0, (512, 512), interpolation=cv2.INTER_NEAREST)
    else:
        grid_cols = 2 if n <= 4 else math.ceil(math.sqrt(n))
        grid_rows = math.ceil(n / grid_cols)
        cell_w = 512 // grid_cols
        cell_h = 512 // grid_rows
        left_bgr = np.full((512, 512, 3), 18, dtype=np.uint8)
        for idx in range(n):
            info = worker_infos[idx] if idx < len(worker_infos) else {}
            tile = _draw_tile(
                preview_povs[idx],
                idx,
                info,
                is_fhd_worker=(idx == 0 and fhd_enabled),
                is_recording=(idx == 0 and bool(info.get("is_recording_clip", False))),
            )
            if cell_w != 256 or cell_h != 256:
                tile = cv2.resize(tile, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
            r = idx // grid_cols
            c = idx % grid_cols
            left_bgr[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w] = tile

    if status_banner:
        cv2.rectangle(left_bgr, (28, 232), (484, 280), (18, 22, 56), -1)
        cv2.rectangle(left_bgr, (28, 232), (484, 280), (80, 200, 255), 2)
        cv2.putText(left_bgr, status_banner[:44], (40, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (120, 240, 255), 1, cv2.LINE_AA)

    # Right top: W0 64x64 AI input (4x nearest -> 256x256)
    ai_view_rgb = np.repeat(np.repeat(w0_pov_64, 4, axis=0), 4, axis=1)
    ai_bgr = cv2.cvtColor(ai_view_rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(ai_bgr, (0, 0), (256, 22), (16, 16, 16), -1)
    cv2.putText(ai_bgr, "W0 AI Input (64x64 RGB)", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 235, 255), 1, cv2.LINE_AA)
    cv2.rectangle(ai_bgr, (0, 0), (255, 255), (55, 55, 55), 1)

    # Right bottom: 256x256 telemetry HUD
    tot_mined = sum(int(inf.get("blocks_mined", 0)) for inf in worker_infos)
    tot_picked = sum(int(inf.get("items_picked", 0)) for inf in worker_infos)
    tot_crafted = sum(int(inf.get("items_crafted", 0)) for inf in worker_infos)
    tot_cells = sum(int(inf.get("visited_cells", 0)) for inf in worker_infos)
    max_disp = max((float(inf.get("max_displacement", 0.0)) for inf in worker_infos), default=0.0)
    w0_rec = bool(worker_infos[0].get("is_recording_clip", False)) if worker_infos else False

    hud = np.full((256, 256, 3), 22, dtype=np.uint8)
    cv2.rectangle(hud, (0, 0), (255, 255), (55, 55, 55), 1)

    lines = [
        (f"Worlds: x{n} (Continuous)", (235, 235, 235)),
        (f"Step: {step:,} / {total_steps:,}", (235, 235, 235)),
        (f"Speed: {sps:5.1f} dec/s", (190, 230, 255)),
        (f"Mined: {tot_mined:4d}  Picked: {tot_picked:3d}", (160, 245, 175)),
        (f"Craft: {tot_crafted:4d}  Cells:  {tot_cells:3d}", (160, 245, 175)),
        (f"Max Disp: {max_disp:5.1f}m", (190, 230, 255)),
        (f"Achv: {total_achievements:2d}   1080p Clips: {clips_saved}", (110, 230, 255)),
        (f"Last: {last_achievement[:24]}", (140, 215, 255)),
        (f"Eps: {epsilon:.2f}   Sleep #{sleep_cycles}", (220, 220, 220)),
        (f"Cur: {curiosity_raw:.4f} (norm {curiosity_norm:.2f})", (170, 225, 255)),
    ]
    y = 22
    for text, color in lines:
        cv2.putText(hud, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
        y += 19

    # Curiosity gauge bar
    bx, by, bw, bh = 10, 214, 236, 16
    cv2.rectangle(hud, (bx, by), (bx + bw, by + bh), (48, 48, 48), -1)
    fill_ratio = min(max(curiosity_norm / 3.0, 0.0), 1.0)
    fill_w = int(bw * fill_ratio)
    bar_color = (70, 210, 120) if fill_ratio < 0.6 else (50, 180, 255)
    if fill_w > 0:
        cv2.rectangle(hud, (bx, by), (bx + fill_w, by + bh), bar_color, -1)
    cv2.rectangle(hud, (bx, by), (bx + bw, by + bh), (110, 110, 110), 1)

    footer = "FHD 60fps REC ACTIVE" if w0_rec else "[Q] Hide Window (keeps training)"
    fcolor = (80, 90, 255) if w0_rec else (175, 175, 175)
    cv2.putText(hud, footer, (10, 246), cv2.FONT_HERSHEY_SIMPLEX, 0.38, fcolor, 1, cv2.LINE_AA)

    right_bgr = np.concatenate([ai_bgr, hud], axis=0)
    canvas_bgr = np.concatenate([left_bgr, right_bgr], axis=1)
    return cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)


class _MJPEGServer:
    """Lightweight stdlib HTTP server streaming the live multi-world dashboard to a browser."""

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
                        b"<html><head><title>Minecraft AI 4-World Live</title>"
                        b"<style>body{background:#111;color:#eee;font-family:sans-serif;text-align:center;margin:16px;}"
                        b"img{border:2px solid #444;max-width:96vw;height:auto;}</style></head>"
                        b"<body><h2>Minecraft Self-Learning AI - Multi-World Live View</h2>"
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
    """Manages an interactive OpenCV multi-world preview window and/or local browser MJPEG stream."""

    def __init__(
        self,
        enable_window: bool = True,
        web_port: int = 0,
        window_name: str = "Minecraft Self-Learning AI - 4-World Live",
        display_scale: float = 1.25,
    ):
        self.enable_window = bool(enable_window)
        self.window_name = window_name
        self._window_open = False
        self._web_server: Optional[_MJPEGServer] = None

        if self.enable_window:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, int(768 * display_scale), int(512 * display_scale))
            self._window_open = True

        if web_port and web_port > 0:
            self._web_server = _MJPEGServer(web_port)
            self._web_server.start()
            print(f"[LIVE WEB] Open http://127.0.0.1:{web_port} in your browser to watch all worlds live!")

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
