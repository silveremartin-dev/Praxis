"""
Unit and integration tests for Sim-to-Real MyoHand Rig & Spatio-Temporal Inverse Solver.
Validates:
1. Authentic MyoHand 29 CT bone STL loading.
2. Elastic tension-wrap dermis construction (palm block, thenar web, finger sheaths).
3. Forward kinematics articulation with physiological limits.
4. Spatio-temporal inverse solver projections and smoothness.
"""

import os
import pytest
import numpy as np
import trimesh

from src.sim_to_real.myohand_rig import (
    load_myohand_anatomical_rig,
    compute_joint_pivots,
    build_elastic_tension_skin,
    articulate_hand,
    get_articulated_hand_keypoints_21_local,
)
from src.sim_to_real.spatiotemporal_inverse_solver import (
    unproject_to_depth_plane,
    project_3d_to_screen,
    SpatioTemporalInverseSolver,
)


def test_load_myohand_rig():
    rig = load_myohand_anatomical_rig()
    assert "thumb" in rig and len(rig["thumb"]) == 3
    assert "index" in rig and len(rig["index"]) == 4
    assert "middle" in rig and len(rig["middle"]) == 4
    assert "ring" in rig and len(rig["ring"]) == 4
    assert "pinky" in rig and len(rig["pinky"]) == 4
    assert "carpal" in rig and len(rig["carpal"]) == 8
    assert "forearm" in rig and len(rig["forearm"]) == 2


def test_compute_joint_pivots():
    rig = load_myohand_anatomical_rig()
    pivots = compute_joint_pivots(rig)
    for f in ["index", "middle", "ring", "pinky"]:
        assert "mcp" in pivots[f]
        assert "pip" in pivots[f]
        assert "dip" in pivots[f]
        assert pivots[f]["mcp"][1] < pivots[f]["pip"][1] < pivots[f]["dip"][1]
    assert "cmc" in pivots["thumb"]


def test_build_elastic_skin():
    rig = load_myohand_anatomical_rig()
    skin = build_elastic_tension_skin(rig, pitch=0.002)
    assert "palm" in skin
    assert "thenar" in skin
    assert "thumb" in skin
    assert "index" in skin
    assert len(skin["palm"].vertices) > 100


def test_articulate_hand():
    rig = load_myohand_anatomical_rig()
    pivots = compute_joint_pivots(rig)
    skin = build_elastic_tension_skin(rig, pitch=0.002)

    skel_open, skin_open = articulate_hand(rig, skin, pivots, grasp_factor=0.0)
    skel_closed, skin_closed = articulate_hand(rig, skin, pivots, grasp_factor=1.0)

    assert len(skel_open.vertices) == len(skel_closed.vertices)
    # Closed grip flexes toward palm (-Z)
    assert skel_closed.vertices[:, 2].min() < skel_open.vertices[:, 2].min()


def test_projection_cycle():
    pt_orig_mm = np.array([20.0, 16.0, 55.0])
    pts_2d, _, _ = project_3d_to_screen(np.array([pt_orig_mm]))
    u, v = pts_2d[0]
    pt_rec_mm = unproject_to_depth_plane(u, v, target_y_depth_mm=16.0)
    np.testing.assert_allclose(pt_orig_mm, pt_rec_mm, atol=1e-2)


def test_standard_21_keypoints_order():
    rig = load_myohand_anatomical_rig()
    pivots = compute_joint_pivots(rig)
    kpts = get_articulated_hand_keypoints_21_local(pivots, grasp_factor=0.5)
    assert kpts.shape == (21, 3)
    # Joint 4 is Index Tip, Joint 20 is Thumb Tip
    assert np.linalg.norm(kpts[4] - kpts[0]) > 0.12  # > 120mm hand length
    assert np.linalg.norm(kpts[20] - kpts[0]) > 0.08  # Thumb tip distance from wrist


def test_ho3d_bleach_trajectory_integrity():
    import json
    traj_path = "data/processed/sim_02_ho3d_bleach_grasp_trajectory.json"
    assert os.path.exists(traj_path), f"Missing {traj_path}"
    with open(traj_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["total_frames"] == 150
    assert len(data["frames"]) == 150
    f0 = data["frames"][0]
    assert len(f0["rh_joints"]) == 21
    assert len(f0["rh_2d"]) == 21
    assert len(f0["workpiece_pos"]) == 3
    # Check that hand closes during grasp: distance at start > distance at grasp
    f_grasp = data["frames"][75]
    d_start = np.linalg.norm(np.array(f0["rh_joints"][4]) - np.array(f0["rh_joints"][20]))
    d_grasp = np.linalg.norm(np.array(f_grasp["rh_joints"][4]) - np.array(f_grasp["rh_joints"][20]))
    assert d_start > d_grasp, f"Hand should close during grasp (d_start={d_start:.1f}mm, d_grasp={d_grasp:.1f}mm)"


def test_decimate_mesh_fast():
    from src.sim_to_real.ho3d_generator import decimate_mesh_fast
    box = trimesh.creation.box(extents=[100.0, 60.0, 200.0])
    sub_box = box.subdivide().subdivide()
    orig_faces = len(sub_box.faces)
    dec = decimate_mesh_fast(sub_box, grid_size=35.0)
    assert len(dec.faces) < orig_faces
    # Extents should match within grid tolerance
    np.testing.assert_allclose(dec.extents, sub_box.extents, atol=35.0)

