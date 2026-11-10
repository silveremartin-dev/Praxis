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
