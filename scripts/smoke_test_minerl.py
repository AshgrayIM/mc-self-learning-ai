"""Stage 2 Smoke Test: Verify MineRL 1.0.2 launch, 64x64 RGB observation, PyTorch CUDA, and MP4 recording."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# Ensure local src/ is importable without editable install
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def check_runtime_environment() -> None:
    print("=== Runtime Environment Check ===")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"JAVA_HOME: {os.environ.get('JAVA_HOME', '<unset>')}")

    try:
        proc = subprocess.run(
            ["java", "-version"],
            capture_output=True,
            text=True,
            check=False,
        )
        java_out = (proc.stderr or proc.stdout).strip().splitlines()
        first_line = java_out[0] if java_out else "<no output>"
        print(f"Java: {first_line}")
        if "1.8." not in first_line:
            print("[WARNING] MineRL requires Java 8 (1.8.x). Current Java may fail.")
    except FileNotFoundError as exc:
        raise RuntimeError(
            "`java` executable not found in PATH. Activate the mc-ai Conda env with OpenJDK 8."
        ) from exc

    import importlib.metadata
    import torch

    print(f"MineRL: {importlib.metadata.version('minerl')}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        x = torch.randn(1, 3, 64, 64, device="cuda")
        _ = (x * x).mean().item()
        print("CUDA tensor smoke op: OK")
    else:
        print("[WARNING] CUDA is not available. Training will fall back to CPU.")


def upscale_nearest(frame: np.ndarray, scale: int) -> np.ndarray:
    if scale <= 1:
        return frame
    return np.repeat(np.repeat(frame, scale, axis=0), scale, axis=1)


def sample_safe_random_action(env) -> dict:
    action = env.action_space.no_op()
    # Random exploration movements without opening menus/inventory
    action["forward"] = int(np.random.rand() < 0.7)
    action["back"] = int(action["forward"] == 0 and np.random.rand() < 0.15)
    action["left"] = int(np.random.rand() < 0.2)
    action["right"] = int(action["left"] == 0 and np.random.rand() < 0.2)
    action["jump"] = int(np.random.rand() < 0.2)
    action["sprint"] = int(action["forward"] == 1 and np.random.rand() < 0.4)
    action["attack"] = int(np.random.rand() < 0.15)
    if "camera" in action:
        action["camera"] = np.array(
            [np.random.uniform(-4.0, 4.0), np.random.uniform(-12.0, 12.0)],
            dtype=np.float32,
        )
    return action


def run_smoke_test(env_id: str, steps: int, output_path: Path, fps: int, video_scale: int, seed: int) -> None:
    check_runtime_environment()

    import imageio.v2 as imageio
    import minerl  # noqa: F401
    from mc_ai.env_spec import make_exploration_env

    np.random.seed(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Launching Minecraft Environment: {env_id} ===")
    t0 = time.time()
    env = make_exploration_env(
        env_id=env_id,
        obs_size=64,
        render_resolution=(256, 256),
        max_episode_steps=max(steps + 50, 500),
    )
    frames: list[np.ndarray] = []

    try:
        obs = env.reset()
        reset_elapsed = time.time() - t0
        print(f"Environment reset complete in {reset_elapsed:.1f}s")

        if "pov" not in obs:
            raise RuntimeError(f"Expected 'pov' key in observation, got keys: {list(obs.keys())}")

        pov = obs["pov"]
        print(f"Initial POV shape: {pov.shape}, dtype: {pov.dtype}, min/max: {pov.min()}/{pov.max()}")
        if pov.shape != (64, 64, 3):
            raise AssertionError(f"Expected 64x64x3 RGB frame, got {pov.shape}")

        frames.append(upscale_nearest(pov.copy(), video_scale))

        step_start = time.time()
        total_reward = 0.0
        for step in range(1, steps + 1):
            action = sample_safe_random_action(env)
            obs, reward, done, info = env.step(action)
            total_reward += float(reward)

            pov = obs["pov"]
            if pov.shape != (64, 64, 3):
                raise AssertionError(f"Step {step}: expected 64x64x3 frame, got {pov.shape}")
            frames.append(upscale_nearest(pov.copy(), video_scale))

            if step % 50 == 0 or step == steps:
                elapsed = time.time() - step_start
                sps = step / max(elapsed, 1e-6)
                loc = obs.get("location_stats", {})
                xpos = float(loc.get("xpos", 0.0))
                zpos = float(loc.get("zpos", 0.0))
                print(
                    f"Step {step}/{steps} | sps={sps:.1f} | "
                    f"pov_mean={pov.mean():.1f} | pos=({xpos:.1f}, {zpos:.1f})"
                )

            if done:
                print(f"Episode ended early at step {step}; resetting.")
                obs = env.reset()
                frames.append(upscale_nearest(obs["pov"].copy(), video_scale))
    finally:
        env.close()
        print("Environment closed cleanly.")

    print(f"\n=== Writing MP4 Video: {output_path} ===")
    with imageio.get_writer(str(output_path), fps=fps, codec="libx264", quality=8) as writer:
        for frame in frames:
            writer.append_data(frame)

    file_size = output_path.stat().st_size
    if file_size <= 0:
        raise RuntimeError(f"Video file was created but is empty: {output_path}")

    print(
        f"Smoke test PASSED! Saved {len(frames)} frames "
        f"({frames[0].shape[1]}x{frames[0].shape[0]} @ {fps}fps, {file_size / 1024:.1f} KB) -> {output_path}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MineRL Stage 2 Smoke Test")
    parser.add_argument("--env", default="MineRLExplore64-v0", help="MineRL Gym environment ID")
    parser.add_argument("--steps", type=int, default=150, help="Number of random steps to execute")
    parser.add_argument("--output", default="videos/smoke_test.mp4", help="Output MP4 file path")
    parser.add_argument("--fps", type=int, default=20, help="Output video FPS")
    parser.add_argument("--video-scale", type=int, default=4, help="Nearest-neighbor scale factor for viewing")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_smoke_test(
        env_id=args.env,
        steps=args.steps,
        output_path=Path(args.output),
        fps=args.fps,
        video_scale=args.video_scale,
        seed=args.seed,
    )
