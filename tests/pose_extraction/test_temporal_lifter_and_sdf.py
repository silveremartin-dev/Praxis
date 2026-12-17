"""Unit tests for TemporalHandLifterNet, chirality mirroring, SDF Contact Barrier, and YouTube 6-DoF Tracker."""

import numpy as np
import torch

from src.physics_sanitizer.sdf import project_joints_outside_box_sdf
from src.pose_extraction.learned_3d_lifter import (
    TemporalHandLifterNet,
    build_temporal_windows,
    extract_vision_features,
)
from src.pose_extraction.youtube_object_tracker import (
    estimate_youtube_camera_intrinsics,
    track_youtube_workpiece_6dof,
)


def test_temporal_hand_lifter_forward_and_windowing():
    t_len = 15
    feats = np.random.randn(t_len, 152).astype(np.float32)
    wins = build_temporal_windows(feats, window_size=7)
    assert wins.shape == (t_len, 7, 152)

    net = TemporalHandLifterNet(in_dim=152, hidden_dim=64, window_size=7)
    x = torch.from_numpy(wins)
    rays = torch.zeros((t_len, 2), dtype=torch.float32)
    out = net(x, rays)
    assert out.shape == (t_len, 21, 3)
    assert torch.isfinite(out).all()


def test_extract_vision_features_mirror_chirality():
    pts_2d = np.random.uniform(100, 500, size=(21, 2))
    pts_w = np.random.uniform(-0.1, 0.1, size=(21, 3))
    f_r = extract_vision_features(pts_2d, pts_w, 600.0, 600.0, 320.0, 240.0, mirror_x=False)
    f_l = extract_vision_features(pts_2d, pts_w, 600.0, 600.0, 320.0, 240.0, mirror_x=True)
    assert f_r.shape == (152,)
    assert f_l.shape == (152,)
    # u_n for joint 0 is negated when mirrored
    assert np.isclose(f_r[0], -f_l[0], atol=1e-5)


def test_sdf_contact_barrier_projects_penetrating_joints():
    # Box centered at origin with half-extents [20, 20, 20] mm
    joints = np.zeros((21, 3), dtype=np.float64)
    joints[0] = [50.0, 0.0, 0.0]   # outside
    joints[8] = [5.0, 2.0, 1.0]    # deeply penetrating inside box
    joints[4] = [-19.5, 0.0, 0.0]  # barely inside box

    sanitized, stats = project_joints_outside_box_sdf(
        joints,
        box_center_mm=np.zeros(3),
        box_rot_matrix=np.eye(3),
        box_half_extents_mm=np.array([20.0, 20.0, 20.0]),
        min_clearance_mm=0.5,
    )
    assert stats["max_penetration_before_mm"] > 10.0
    assert stats["max_penetration_after_mm"] == 0.0
    assert stats["projected_joints"] >= 2
    # Rigid whole-hand projection must preserve 100% of bone lengths (zero stretching)
    assert np.isclose(
        np.linalg.norm(sanitized[8] - sanitized[0]),
        np.linalg.norm(joints[8] - joints[0]),
        atol=1e-4,
    )


def test_youtube_intrinsics_and_6dof_tracker():
    fx, fy, cx, cy = estimate_youtube_camera_intrinsics(1280, 720)
    assert fx > 900.0 and cx == 640.0 and cy == 360.0

    # Synthetic 15-frame bimanual motion
    rh = [np.tile([50.0 + i, 10.0, 0.0], (21, 1)).tolist() for i in range(15)]
    lh = [np.tile([-50.0 + i, 10.0, 0.0], (21, 1)).tolist() for i in range(15)]
    poses = track_youtube_workpiece_6dof(rh, lh, [40.0, 30.0, 60.0], fx, fy, cx, cy, 1280, 720)
    assert len(poses) == 15
    assert "workpiece_pos" in poses[0] and len(poses[0]["wp_bbox_2d"]) == 8
