"""Unit tests for the 5 physical & biomechanical constraints (`kinematic_physics_constraints.py`)."""

import numpy as np

from src.physics_sanitizer.kinematic_physics_constraints import (
    couple_hands_and_workpiece_depth,
    enforce_inter_hand_and_object_non_penetration,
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


def test_couple_hands_and_workpiece_depth_eliminates_40cm_float():
    he = [20.0, 25.0, 11.0]
    # Workpiece centered at origin in 3D and (0.5, 0.5) in 2D
    wp = [
        {"workpiece_pos": [0.0, 0.0, 0.0], "workpiece_quat": [0.0, 0.0, 0.0, 1.0], "wp_2d": [0.5, 0.5]}
        for _ in range(10)
    ]
    # Hand floating 400mm away along Z in 3D, but visibly touching the workpiece in 2D (0.51, 0.50)
    h_float = _canonical_hand(1.0) + np.array([0.0, -50.0, 400.0])
    orig_bone_len = float(np.linalg.norm(h_float[9] - h_float[0]))
    rh_3d = [h_float.tolist() for _ in range(10)]
    lh_3d = [[[0.0, 0.0, 0.0]] * 21 for _ in range(10)]
    rh_2d = [[[0.51, 0.50]] * 21 for _ in range(10)]
    lh_2d = [[[-1.0, -1.0]] * 21 for _ in range(10)]

    new_rh, _ = couple_hands_and_workpiece_depth(wp, rh_3d, lh_3d, rh_2d, lh_2d, he)
    final_hand = np.asarray(new_rh[-1], dtype=np.float64)
    # Closest fingertip converged from ~400 mm away to within ~5 mm of workpiece surface
    dist_after = float(np.min(np.linalg.norm(final_hand[[4, 8, 12, 16, 20]], axis=1)))
    assert dist_after < 45.0
    # Rigid bone length preserved 100%
    assert np.isclose(float(np.linalg.norm(final_hand[9] - final_hand[0])), orig_bone_len, atol=0.1)


def test_inter_hand_and_object_non_penetration_allows_contact_zero_overlap():
    he = [20.0, 20.0, 20.0]
    wp = [{"workpiece_pos": [0.0, 0.0, 0.0], "workpiece_quat": [0.0, 0.0, 0.0, 1.0]}]
    # Both hands overlapping each other AND penetrating the workpiece box
    h_rh = _canonical_hand(1.0) + np.array([2.0, -40.0, 0.0])
    h_lh = _canonical_hand(1.0) + np.array([-2.0, -40.0, 0.0])
    out_rh, out_lh, audit = enforce_inter_hand_and_object_non_penetration(
        wp, [h_rh.tolist()], [h_lh.tolist()], he, min_hand_bone_clearance_mm=8.0, object_clearance_mm=0.5
    )
    rh_a = np.asarray(out_rh[0], dtype=np.float64)
    lh_a = np.asarray(out_lh[0], dtype=np.float64)
    # Zero hand-to-object penetration
    assert audit["max_penetration_after_mm"] == 0.0
    assert audit["inter_hand_separations"] == 1
    # Hands separated from interpenetration
    assert float(np.linalg.norm(rh_a[9] - lh_a[9])) >= 8.0
    # Zero thumb/finger bone stretching after SDF projection!
    orig_thumb_len = float(np.linalg.norm(h_rh[4] - h_rh[3]))
    after_thumb_len = float(np.linalg.norm(rh_a[4] - rh_a[3]))
    assert np.isclose(orig_thumb_len, after_thumb_len, atol=0.1)


def test_bimanual_finger_touch_closes_10cm_gap_rigidly():
    he = [20.0, 20.0, 20.0]
    wp = [
        {"workpiece_pos": [0.0, 0.0, 0.0], "workpiece_quat": [0.0, 0.0, 0.0, 1.0], "wp_2d": [0.1, 0.1]}
        for _ in range(8)
    ]
    # Hands 100mm apart in 3D, but their fingertips touch in 2D (0.50 vs 0.52)
    h_rh = _canonical_hand(1.0) + np.array([50.0, 0.0, 0.0])
    h_lh = _canonical_hand(1.0) + np.array([-50.0, 0.0, 0.0])
    rh_3d = [h_rh.tolist() for _ in range(8)]
    lh_3d = [h_lh.tolist() for _ in range(8)]
    rh_2d = [[[0.52, 0.50]] * 21 for _ in range(8)]
    lh_2d = [[[0.50, 0.50]] * 21 for _ in range(8)]

    out_rh, out_lh = couple_hands_and_workpiece_depth(wp, rh_3d, lh_3d, rh_2d, lh_2d, he)
    r_f = np.asarray(out_rh[-1], dtype=np.float64)
    l_f = np.asarray(out_lh[-1], dtype=np.float64)
    min_tip_d = float(np.min(np.linalg.norm(r_f[[4, 8, 12, 16, 20], None, :] - l_f[None, [4, 8, 12, 16, 20], :], axis=-1)))
    assert min_tip_d < 20.0
    assert np.isclose(float(np.linalg.norm(r_f[4] - r_f[3])), float(np.linalg.norm(h_rh[4] - h_rh[3])), atol=0.1)
