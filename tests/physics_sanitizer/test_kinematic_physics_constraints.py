"""Unit tests for the 5 physical & biomechanical constraints (`kinematic_physics_constraints.py`)."""

import numpy as np

from src.physics_sanitizer.kinematic_physics_constraints import (
    enforce_rigid_bone_lengths_and_joint_limits,
    enforce_tabletop_and_object_inertia,
    enforce_wrist_angular_velocity_limit,
)


def _canonical_hand(scale: float = 1.0) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float64)
    # 5 straight fingers extending along +Y spaced along X
    for f_i, x_off in enumerate([-30.0, -15.0, 0.0, 15.0, 30.0]):
        base = 1 + f_i * 4
        for seg in range(4):
            pts[base + seg] = [x_off * scale, (seg + 1) * 25.0 * scale, 0.0]
    return pts


def test_rigid_bone_lengths_eliminates_stretching():
    seq = [_canonical_hand(1.0) for _ in range(5)]
    seq[2] = _canonical_hand(1.8)  # sudden 80% stretch glitch on frame 2
    out = enforce_rigid_bone_lengths_and_joint_limits(seq)
    l0 = np.linalg.norm(out[0][9] - out[0][0])
    l2 = np.linalg.norm(out[2][9] - out[2][0])
    assert np.isclose(l0, l2, atol=1e-4)


def test_wrist_angular_velocity_clamps_180deg_flip():
    h0 = _canonical_hand(1.0)
    h1_flip = h0.copy()
    h1_flip[:, 0] = -h1_flip[:, 0]  # sudden 180-deg flip around Y in 1 frame!
    out = enforce_wrist_angular_velocity_limit([h0, h1_flip], fps=30.0, max_omega_rad_s=10.0)
    # After clamping, index MCP (5) should stay near -15, not jump to +15
    assert out[1][5, 0] < 0.0


def test_tabletop_inertia_and_coulomb_grasp_snap():
    he = [20.0, 20.0, 20.0]
    # 3 frames: frame 0 resting at y=20 (table at y=0), frame 1 untouched trying to teleport to x=500,
    # frame 2 lifted to y=60 with fingertip hovering 10mm outside surface
    wp = [
        {"workpiece_pos": [0.0, 20.0, 0.0], "workpiece_quat": [0.0, 0.0, 0.0, 1.0]},
        {"workpiece_pos": [500.0, 20.0, 0.0], "workpiece_quat": [0.0, 0.0, 0.0, 1.0]},
        {"workpiece_pos": [0.0, 60.0, 0.0], "workpiece_quat": [0.0, 0.0, 0.0, 1.0]},
    ]
    h_far = _canonical_hand(1.0) + np.array([300.0, 20.0, 0.0])
    h_grasp = _canonical_hand(1.0)
    h_grasp[8] = [30.0, 60.0, 0.0]  # index tip hovering 10mm outside X=+20 face
    rh = [h_far.tolist(), h_far.tolist(), h_grasp.tolist()]
    lh = [[[0.0, 0.0, 0.0]] * 21 for _ in range(3)]

    new_wp, new_rh, _, y_tab = enforce_tabletop_and_object_inertia(wp, rh, lh, he)
    # Frame 1 was untouched -> stayed locked at x=0 instead of teleporting to 500
    assert abs(new_wp[1]["workpiece_pos"][0]) < 1.0
    # Frame 2 was lifted -> index tip (8) snapped from X=30.0 to X=20.5 (0.5mm contact)
    assert np.isclose(new_rh[2][8][0], 20.5, atol=0.2)
    assert y_tab <= 0.5
