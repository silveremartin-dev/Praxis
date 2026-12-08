"""Unit tests for `PraxisActionChunkingPolicy` and closed-loop rollout evaluation."""

import numpy as np
import torch

from src.policy.action_chunking_policy import (
    PraxisActionChunkingPolicy,
    rollout_closed_loop_episode,
)


def test_action_chunking_policy_forward_shape():
    model = PraxisActionChunkingPolicy(state_dim=70, action_dim=63, chunk_size=8, hidden_dim=64)
    x = torch.randn(4, 70)
    out = model(x)
    assert out.shape == (4, 8, 63)
    assert torch.isfinite(out).all()


def test_closed_loop_rollout_metrics():
    model = PraxisActionChunkingPolicy(state_dim=70, action_dim=63, chunk_size=8, hidden_dim=32)
    gt_hand = np.zeros((20, 21, 3), dtype=np.float64)
    gt_wp = np.zeros((20, 7), dtype=np.float64)
    mean = np.zeros(70, dtype=np.float32)
    std = np.ones(70, dtype=np.float32)
    pred, met = rollout_closed_loop_episode(model, mean, std, gt_hand, gt_wp, replan_every=4)
    assert pred.shape == (20, 21, 3)
    assert "closed_loop_mpjpe_mm" in met and "reach_success" in met
