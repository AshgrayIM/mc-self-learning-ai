"""Unit and MineRL integration tests for v2 self-progressing AI modules."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mc_ai.agent import AgentConfig, SelfLearningAgent
from mc_ai.memory.replay_buffer import DualMemoryReplayBuffer
from mc_ai.models.encoder import VisualEncoder, preprocess_obs
from mc_ai.models.icm import IntrinsicCuriosityModule
from mc_ai.progression import ProgressionRewardTracker


def test_visual_encoder(device: torch.device) -> None:
    enc = VisualEncoder(in_channels=12, feature_dim=512).to(device)
    dummy = np.random.randint(0, 256, size=(8, 4, 64, 64, 3), dtype=np.uint8)
    x = preprocess_obs(dummy, device=device)
    assert x.shape == (8, 12, 64, 64), f"Unexpected preprocessed shape: {x.shape}"
    feat = enc(x)
    assert feat.shape == (8, 512), f"Unexpected feature shape: {feat.shape}"
    assert torch.isfinite(feat).all(), "VisualEncoder produced non-finite values"
    feat.pow(2).mean().backward()
    print("[PASS] IMPALA VisualEncoder (4-frame stack) forward/backward on", device)


def test_icm_module(device: torch.device) -> None:
    icm = IntrinsicCuriosityModule(num_actions=14, in_channels=12, feature_dim=512, hidden_dim=512).to(device)
    obs = torch.rand(16, 12, 64, 64, device=device)
    next_obs = torch.rand(16, 12, 64, 64, device=device)
    actions = torch.randint(0, 14, (16,), device=device)

    out = icm(obs, next_obs, actions)
    assert out["intrinsic_reward"].shape == (16,)
    assert (out["intrinsic_reward"] >= 0).all()
    assert torch.isfinite(out["icm_loss"])
    out["icm_loss"].backward()
    print(
        f"[PASS] ICM (v2) forward/backward | icm_loss={out['icm_loss'].item():.4f} "
        f"| mean_curiosity={out['intrinsic_reward'].mean().item():.4f}"
    )


def test_progression_tracker() -> None:
    tracker = ProgressionRewardTracker()
    obs0 = {
        "location_stats": {"xpos": 0.0, "zpos": 0.0, "pitch": 0.0},
        "mine_block": {"oak_log": 0, "dirt": 0},
        "pickup": {"oak_log": 0},
    }
    tracker.reset(obs0)
    obs1 = {
        "location_stats": {"xpos": 6.0, "zpos": 0.0, "pitch": 0.0},
        "mine_block": {"oak_log": 1, "dirt": 0},
        "pickup": {"oak_log": 1},
    }
    res1 = tracker.step(obs1)
    assert res1["spatial_reward"] > 0
    assert res1["discovery_reward"] > 5.0
    assert res1["blocks_mined"] == 1.0
    assert res1["items_picked"] == 1.0
    print(
        f"[PASS] ProgressionRewardTracker | spatial={res1['spatial_reward']:.2f} "
        f"| discovery={res1['discovery_reward']:.2f} | unique={int(res1['unique_discoveries'])}"
    )


def test_dual_memory_and_agent(device: torch.device) -> None:
    buf = DualMemoryReplayBuffer(short_term_capacity=50, long_term_capacity=30, obs_shape=(4, 64, 64, 3), seed=7)
    for i in range(80):
        obs = np.random.randint(0, 256, size=(4, 64, 64, 3), dtype=np.uint8)
        next_obs = np.random.randint(0, 256, size=(4, 64, 64, 3), dtype=np.uint8)
        buf.add(obs, i % 14, 0.5, next_obs, done=(i % 20 == 19), curiosity=float(i) / 80.0)
    assert len(buf) == 50
    assert buf.long_term_size == 30
    batch = buf.sample(batch_size=16, device=device, long_term_ratio=0.5)
    assert batch.obs.shape == (16, 12, 64, 64)
    print("[PASS] DualMemoryReplayBuffer (4-frame stack) storage & mixed sampling")

    cfg = AgentConfig(
        num_actions=14,
        frame_stack=4,
        batch_size=16,
        updates_per_step=2,
        short_term_capacity=200,
        long_term_capacity=100,
        sleep_steps=6,
    )
    agent = SelfLearningAgent(cfg, device=device)
    for step in range(12):
        obs_b = np.random.randint(0, 256, size=(4, 4, 64, 64, 3), dtype=np.uint8)
        next_b = np.random.randint(0, 256, size=(4, 4, 64, 64, 3), dtype=np.uint8)
        acts = agent.select_actions_batch(obs_b)
        agent.observe_batch(obs_b, acts, [0.0] * 4, next_b, [False] * 4, [0.25] * 4)
        if step >= 5:
            wake_m = agent.wake_update()
            assert wake_m is not None and np.isfinite(wake_m["td_loss"])

    sleep_m = agent.sleep_consolidate(num_steps=6)
    assert sleep_m["sleep_steps"] == 6.0
    assert np.isfinite(sleep_m["sleep_td_loss"])
    assert agent.sleep_cycles == 1
    print(
        f"[PASS] Agent v2 batched wake + AMP sleep | sleep_td={sleep_m['sleep_td_loss']:.4f} "
        f"| sleep_distill={sleep_m['sleep_distill_loss']:.4f} | sleep_icm={sleep_m['sleep_icm_loss']:.4f}"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "test_ckpt_v2.pt"
        agent.save_checkpoint(ckpt_path)
        agent2 = SelfLearningAgent(cfg, device=device)
        agent2.load_checkpoint(ckpt_path)
        assert agent2.total_steps == agent.total_steps
        probe = np.random.randint(0, 256, size=(4, 64, 64, 3), dtype=np.uint8)
        assert agent.select_action(probe, greedy=True) == agent2.select_action(probe, greedy=True)
    print("[PASS] Checkpoint v2 save/load exact reproducibility")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test v2 self-progressing AI modules")
    parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running v2 unit tests on device: {device}")
    test_visual_encoder(device)
    test_icm_module(device)
    test_progression_tracker()
    test_dual_memory_and_agent(device)
    print("ALL V2 UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
