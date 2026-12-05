"""Unit tests for the blind monocular 2D-to-3D hand solver and learned 3D lifter."""

import numpy as np
import torch
from src.pose_extraction.learned_3d_lifter import (
    MonocularHandLifterNet,
    compute_hand_loss,
    extract_vision_features,
)
from src.pose_extraction.monocular_hand_solver import evaluate_against_mocap


def test_extract_vision_features_shape():
    pts_2d = np.random.uniform(100, 400, size=(21, 2))
    pts_w = np.random.uniform(-0.1, 0.1, size=(21, 3))
    feat = extract_vision_features(pts_2d, pts_w, fx=615.0, fy=615.0, cx=320.0, cy=240.0)
    assert feat.shape == (152,)
    assert np.all(np.isfinite(feat))


def test_lifter_forward_and_loss():
    net = MonocularHandLifterNet(in_dim=152, hidden_dim=64, dropout=0.0)
    x = torch.randn(4, 152)
    r = torch.randn(4, 2) * 0.2
    y = torch.randn(4, 21, 3) * 50.0 + torch.tensor([[[0.0, 0.0, 900.0]]])
    pred = net(x, r)
    assert pred.shape == (4, 21, 3)
    loss, abs_e, rel_e = compute_hand_loss(pred, y)
    assert torch.isfinite(loss)
    assert abs_e.item() >= 0.0
    assert rel_e.item() >= 0.0


def test_evaluate_against_mocap_exact_match():
    pts_3d = [np.linspace(1.0, 63.0, 63).reshape(21, 3).tolist()]
    pts_2d = [np.full((21, 2), 0.5).tolist()]
    res = evaluate_against_mocap(pts_3d, pts_2d, pts_3d, pts_2d)
    assert res["detection_rate_pct"] == 100.0
    assert res["mean_mpjpe_3d_mm"] == 0.0
    assert res["mean_root_rel_mpjpe_mm"] == 0.0
    assert res["mean_error_2d_px"] == 0.0
