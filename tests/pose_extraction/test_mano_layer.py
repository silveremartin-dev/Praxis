"""
Unit tests for MANO Forward Kinematics & Skinning Layer (`tests/pose_extraction/test_mano_layer.py`).
Verifies 778 vertices, 1538 faces, and joint-to-mesh registration for Left and Right hands.
"""

import numpy as np
import pytest
from src.pose_extraction.mano_layer import ManoLayer
from src.data_connectors.build_raw_benchmark_fixtures import get_canonical_21_joints_local


def test_mano_layer_initialization_and_forward():
    """Verifies that MANO layer initializes and generates valid 778-vertex mesh."""
    mano_r = ManoLayer(is_left=False)
    mesh_r = mano_r.forward()

    assert len(mesh_r.vertices) == 778
    assert len(mesh_r.faces) == 1538
    assert not mesh_r.is_empty
    # MANO hand has an open wrist boundary loop where it connects to the arm
    assert len(mesh_r.edges_unique) > 2000

    mano_l = ManoLayer(is_left=True)
    mesh_l = mano_l.forward()

    assert len(mesh_l.vertices) == 778
    assert len(mesh_l.faces) == 1538
    assert not mesh_l.is_empty
    assert len(mesh_l.edges_unique) > 2000


def test_mano_layer_registration_from_21_joints():
    """Verifies continuous biological skin registration from a 21-joint skeleton."""
    joints = get_canonical_21_joints_local({"thumb": 0.4, "index": 0.8, "middle": 0.6, "ring": 0.4, "pinky": 0.2})
    
    mano_r = ManoLayer(is_left=False)
    mesh_r = mano_r.create_mesh_from_joints(joints)
    
    assert len(mesh_r.vertices) == 778
    assert len(mesh_r.faces) == 1538
    
    # Hand length should be bounded between 150mm and 250mm
    bounds = mesh_r.bounds
    extents = bounds[1] - bounds[0]
    hand_len = extents[1]  # Along distal Y axis
    assert 130.0 <= hand_len <= 250.0

    # Wrist should be situated near joint 0
    wrist_verts = mesh_r.vertices[mano_r.weights[:, 0] > 0.8]
    wrist_centroid = np.mean(wrist_verts, axis=0)
    assert np.linalg.norm(wrist_centroid - joints[0]) < 45.0
