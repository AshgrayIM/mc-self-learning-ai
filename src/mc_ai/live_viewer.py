"""Real-time 2x2 Multi-World Gameplay & Bottom Telemetry Dashboard (OpenCV window + browser MJPEG stream)."""

from __future__ import annotations

import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

import cv2
import numpy as np


def _draw_tile(
    tile_rgb: np.ndarray,
    tile_size: int,
    worker_idx: int,
    info: Dict[str, Any],
    is_fhd_worker: bool = False,
    is_recording: bool = False,
) -> np.ndarray:
    """Render a square BGR worker tile with concise per-world telemetry tag."""
    if tile_rgb.shape[0] != tile_size or tile_rgb.shape[1] != tile_size:
        interp = cv2.INTER_LINEAR if tile_size > tile_rgb.shape[0] else cv2.INTER_AREA
        tile_rgb = cv2.resize(tile_rgb, (tile_size, tile_size), interpolation=interp)
    bgr = cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2BGR)

    act = str(info.get("action_name", "-"))
    mined = int(info.get("blocks_mined", 0))
    disp = float(info.get("max_displacement", 0.0))
    hp = float(info.get("hp", 20.0))
    tag = f"W{worker_idx}" + (" [FHD]" if is_fhd_worker else "") + f" | HP:{hp:.0f} | M:{mined} | {disp:.0f}m | {act}"

    cv2.rectangle(bgr, (0, 0), (tile_size, 24), (16, 16, 16), -1)
    cv2.putText(bgr, tag[:42], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 235, 235), 1, cv2.LINE_AA)

    if is_recording:
        rx0 = tile_size - 96
        cv2.rectangle(bgr, (rx0, 26), (tile_size - 4, 46), (20, 20, 130), -1)
        cv2.circle(bgr, (rx0 + 10, 36), 4, (45, 45, 255), -1)
        cv2.putText(bgr, "FHD REC", (rx0 + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.rectangle(bgr, (0, 0), (tile_size - 1, tile_size - 1), (55, 55, 55), 1)
    return bgr


def compose_multiview_hud_frame(
    preview_povs: np.ndarray,
    worker_infos: List[Dict[str, Any]],
    step: int = 0,
    total_steps: int = 0,
    sps: float = 0.0,
    curiosity_raw: float = 0.0,
    curiosity_norm: float = 0.0,
    td_loss: float = 0.0,
    icm_loss: float = 0.0,
    epsilon: float = 0.0,
    sleep_cycles: int = 0,
    mem_short: int = 0,
    mem_long: int = 0,
    total_achievements: int = 0,
    clips_saved: int = 0,
    last_achievement: str = "-",
    fhd_enabled: bool = True,
    status_banner: str = "",
) -> np.ndarray:
    """Compose a clean 640x816 RGB dashboard:
    - Top (640x640): 2x2 grid of 4 parallel Minecraft worlds (320x320 each; or 1x1 640x640 for N=1)
    - Bottom (640x176): Unified 2-column telemetry & curiosity gauge HUD
    """
    n = preview_povs.shape[0]
    grid_w, grid_h = 640, 640

    if n == 1:
        info0 = worker_infos[0] if worker_infos else {}
        top_bgr = _draw_tile(
            preview_povs[0],
            tile_size=640,
            worker_idx=0,
            info=info0,
            is_fhd_worker=fhd_enabled,
            is_recording=bool(info0.get("is_recording_clip", False)),
        )
    else:
        grid_cols = 2 if n <= 4 else math.ceil(math.sqrt(n))
        grid_rows = math.ceil(n / grid_cols)
        cell_w = grid_w // grid_cols
        cell_h = grid_h // grid_rows
        tile_sz = min(cell_w, cell_h)
        top_bgr = np.full((grid_h, grid_w, 3), 18, dtype=np.uint8)
        for idx in range(n):
            info = worker_infos[idx] if idx < len(worker_infos) else {}
            tile = _draw_tile(
                preview_povs[idx],
                tile_size=tile_sz,
                worker_idx=idx,
                info=info,
                is_fhd_worker=(idx == 0 and fhd_enabled),
                is_recording=(idx == 0 and bool(info.get("is_recording_clip", False))),
            )
            r = idx // grid_cols
            c = idx % grid_cols
            top_bgr[r * tile_sz : (r + 1) * tile_sz, c * tile_sz : (c + 1) * tile_sz] = tile

    if status_banner:
        cv2.rectangle(top_bgr, (56, 294), (584, 346), (18, 22, 56), -1)
        cv2.rectangle(top_bgr, (56, 294), (584, 346), (80, 200, 255), 2)
        cv2.putText(
            top_bgr,
            status_banner[:48],
            (72, 326),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (120, 240, 255),
            1,
            cv2.LINE_AA,
        )

    # Bottom unified telemetry panel (640x176)
    tot_mined = sum(int(inf.get("blocks_mined", 0)) for inf in worker_infos)
    tot_picked = sum(int(inf.get("items_picked", 0)) for inf in worker_infos)
    tot_crafted = sum(int(inf.get("items_crafted", 0)) for inf in worker_infos)
    tot_cells = sum(int(inf.get("visited_cells", 0)) for inf in worker_infos)
    max_disp = max((float(inf.get("max_displacement", 0.0)) for inf in worker_infos), default=0.0)
    w0_info = worker_infos[0] if worker_infos else {}
    w0_hp = float(w0_info.get("hp", 20.0))
    w0_food = float(w0_info.get("food", 20.0))
    w0_pitch = float(w0_info.get("pitch", 0.0))
    w0_rec = bool(w0_info.get("is_recording_clip", False))

    hud_h = 176
    hud = np.full((hud_h, grid_w, 3), 20, dtype=np.uint8)
    cv2.rectangle(hud, (0, 0), (grid_w - 1, hud_h - 1), (55, 55, 55), 1)
    cv2.line(hud, (320, 8), (320, 126), (48, 48, 48), 1)

    # Left column: AI Training & Memory
    left_lines = [
        (f"Step: {step:,} / {total_steps:,}  (x{n} Worlds)", (240, 240, 240)),
        (f"Speed: {sps:5.1f} dec/s   |   Eps: {epsilon:.2f}", (190, 230, 255)),
        (f"Loss: TD {td_loss:.3f}   |   ICM {icm_loss:.3f}", (220, 215, 255)),
        (f"Memory: ST {mem_short:,}  |  LT {mem_long:,}", (195, 235, 210)),
        (f"Sleep Cycles: #{sleep_cycles}   |   Cur: {curiosity_raw:.4f}", (175, 225, 255)),
    ]
    y = 24
    for text, color in left_lines:
        cv2.putText(hud, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)
        y += 23

    # Right column: Survival, Progression & YouTube Clips
    right_lines = [
        (f"W0 HP: {w0_hp:4.1f}/20  Food: {w0_food:2.0f}  Pitch: {w0_pitch:+4.0f}", (160, 245, 195)),
        (f"Mined: {tot_mined:4d}  Picked: {tot_picked:3d}  Craft: {tot_crafted:2d}", (160, 245, 175)),
        (f"Explored: {tot_cells:3d} cells  |  Max: {max_disp:5.1f}m", (190, 230, 255)),
        (f"Achv: {total_achievements:2d}  |  1080p60 Clips: {clips_saved}", (110, 230, 255)),
        (f"Last: {last_achievement[:30]}", (140, 215, 255)),
    ]
    y = 24
    for text, color in right_lines:
        cv2.putText(hud, text, (332, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)
        y += 23

    # Bottom full-width Curiosity Gauge Bar
    bx, by, bw, bh = 12, 138, 616, 24
    cv2.rectangle(hud, (bx, by), (bx + bw, by + bh), (45, 45, 45), -1)
    fill_ratio = min(max(curiosity_norm / 3.0, 0.0), 1.0)
    fill_w = int(bw * fill_ratio)
    bar_color = (70, 205, 120) if fill_ratio < 0.6 else (50, 180, 255)
    if fill_w > 0:
        cv2.rectangle(hud, (bx, by), (bx + fill_w, by + bh), bar_color, -1)
    cv2.rectangle(hud, (bx, by), (bx + bw, by + bh), (110, 110, 110), 1)

    bar_label = f"Curiosity Norm: {curiosity_norm:.2f}"
    cv2.putText(hud, bar_label, (bx + 8, by + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 245, 245), 1, cv2.LINE_AA)

    if w0_rec:
        cv2.circle(hud, (bx + 365, by + 12), 5, (50, 60, 255), -1)
        cv2.putText(hud, "FHD 60fps REC ACTIVE", (bx + 377, by + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 125, 255), 1, cv2.LINE_AA)
    else:
        cv2.putText(hud, "[Q] Hide Window (keeps training)", (bx + 365, by + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 210, 210), 1, cv2.LINE_AA)

    canvas_bgr = np.concatenate([top_bgr, hud], axis=0)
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
                        b"<style>body{background:#111;color:#eee;font-family:sans-serif;text-align:center;margin:12px;}"
                        b"img{border:2px solid #444;max-height:92vh;max-width:96vw;}</style></head>"
                        b"<body><h3>Minecraft Self-Learning AI - 4-World Live Dashboard</h3>"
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
        display_scale: float = 1.0,
    ):
        self.enable_window = bool(enable_window)
        self.window_name = window_name
        self._window_open = False
        self._web_server: Optional[_MJPEGServer] = None

        if self.enable_window:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, int(640 * display_scale), int(816 * display_scale))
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
