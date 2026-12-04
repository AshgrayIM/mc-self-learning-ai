"""Unit and MineRL integration tests for Stage 3 self-learning AI modules."""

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


def test_visual_encoder(device: torch.device) -> None:
    enc = VisualEncoder(in_channels=3, feature_dim=256).to(device)
    dummy = np.random.randint(0, 256, size=(8, 64, 64, 3), dtype=np.uint8)
    x = preprocess_obs(dummy, device=device)
    assert x.shape == (8, 3, 64, 64), f"Unexpected preprocessed shape: {x.shape}"
    feat = enc(x)
    assert feat.shape == (8, 256), f"Unexpected feature shape: {feat.shape}"
    assert torch.isfinite(feat).all(), "VisualEncoder produced non-finite values"
    loss = feat.pow(2).mean()
    loss.backward()
    print("[PASS] VisualEncoder forward/backward on", device)


def test_icm_module(device: torch.device) -> None:
    icm = IntrinsicCuriosityModule(num_actions=12, feature_dim=256, hidden_dim=256).to(device)
    obs = torch.rand(16, 3, 64, 64, device=device)
    next_obs = torch.rand(16, 3, 64, 64, device=device)
    actions = torch.randint(0, 12, (16,), device=device)

    out = icm(obs, next_obs, actions)
    assert out["intrinsic_reward"].shape == (16,)
    assert (out["intrinsic_reward"] >= 0).all()
    assert torch.isfinite(out["icm_loss"])
    out["icm_loss"].backward()
    print(
        f"[PASS] ICM forward/backward | icm_loss={out['icm_loss'].item():.4f} "
        f"| mean_curiosity={out['intrinsic_reward'].mean().item():.4f}"
    )


def test_dual_memory_and_agent(device: torch.device) -> None:
    buf = DualMemoryReplayBuffer(short_term_capacity=50, long_term_capacity=30, seed=7)
    for i in range(80):
        obs = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        next_obs = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        buf.add(obs, i % 12, 0.5, next_obs, done=(i % 20 == 19), curiosity=float(i) / 80.0)
    assert len(buf) == 50
    assert buf.long_term_size == 30
    batch = buf.sample(batch_size=16, device=device, long_term_ratio=0.5)
    assert batch.obs.shape == (16, 3, 64, 64)
    print("[PASS] DualMemoryReplayBuffer storage & mixed sampling")

    cfg = AgentConfig(batch_size=16, short_term_capacity=200, long_term_capacity=100, sleep_steps=6)
    agent = SelfLearningAgent(cfg, device=device)
    for step in range(40):
        obs = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        next_obs = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        action = agent.select_action(obs)
        agent.observe(obs, action, 0.0, next_obs, done=(step == 39))
        if step >= 20:
            wake_m = agent.wake_update()
            assert wake_m is not None and np.isfinite(wake_m["td_loss"])

    sleep_m = agent.sleep_consolidate(num_steps=6)
    assert sleep_m["sleep_steps"] == 6.0
    assert np.isfinite(sleep_m["sleep_td_loss"])
    assert np.isfinite(sleep_m["sleep_distill_loss"])
    assert agent.sleep_cycles == 1
    print(
        f"[PASS] Agent wake + sleep consolidation | sleep_td={sleep_m['sleep_td_loss']:.4f} "
        f"| sleep_distill={sleep_m['sleep_distill_loss']:.4f} | sleep_icm={sleep_m['sleep_icm_loss']:.4f}"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "test_ckpt.pt"
        agent.save_checkpoint(ckpt_path)
        agent2 = SelfLearningAgent(cfg, device=device)
        agent2.load_checkpoint(ckpt_path)
        assert agent2.total_steps == agent.total_steps
        assert agent2.sleep_cycles == agent.sleep_cycles
        probe = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
        assert agent.select_action(probe, greedy=True) == agent2.select_action(probe, greedy=True)
    print("[PASS] Checkpoint save/load exact reproducibility")


def test_minerl_integration(device: torch.device, steps: int = 32) -> None:
    import minerl  # noqa: F401
    from mc_ai.action_space import DiscreteExplorationWrapper
    from mc_ai.env_spec import make_exploration_env

    base_env = make_exploration_env(obs_size=64, render_resolution=(256, 256), max_episode_steps=400)
    env = DiscreteExplorationWrapper(base_env, action_repeat=4)
    cfg = AgentConfig(
        num_actions=env.action_space.n,
        batch_size=16,
        short_term_capacity=500,
        long_term_capacity=500,
        sleep_steps=8,
    )
    agent = SelfLearningAgent(cfg, device=device)

    try:
        obs = env.reset()
        pov = obs["pov"]
        assert pov.shape == (64, 64, 3)

        curiosity_sum = 0.0
        wake_updates = 0
        for step in range(steps):
            action = agent.select_action(pov)
            next_obs, ext_r, done, info = env.step(action)
            next_pov = next_obs["pov"]
            obs_m = agent.observe(pov, action, ext_r, next_pov, done)
            curiosity_sum += obs_m["raw_intrinsic_reward"]
            if agent.wake_update() is not None:
                wake_updates += 1
            pov = next_pov
            if done:
                obs = env.reset()
                pov = obs["pov"]

        sleep_m = agent.sleep_consolidate(num_steps=8)
        assert wake_updates > 0
        assert sleep_m["sleep_steps"] == 8.0
        print(
            f"[PASS] MineRL End-to-End integration | steps={steps} | wake_updates={wake_updates} "
            f"| mean_curiosity={curiosity_sum / steps:.4f} | sleep_td={sleep_m['sleep_td_loss']:.4f}"
        )
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Stage 3 AI modules")
    parser.add_argument("--with-minerl", action="store_true", help="Also run live Minecraft integration test")
    parser.add_argument("--steps", type=int, default=32, help="Agent steps for MineRL integration test")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Stage 3 tests on device: {device}")
    test_visual_encoder(device)
    test_icm_module(device)
    test_dual_memory_and_agent(device)
    if args.with_minerl:
        test_minerl_integration(device, steps=args.steps)
    print("ALL STAGE 3 TESTS PASSED!")


if __name__ == "__main__":
    main()
