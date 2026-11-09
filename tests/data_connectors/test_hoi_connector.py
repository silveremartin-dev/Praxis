"""
Tests for Hand-Object Interaction (HOI) dataset connector and MuJoCo simulation.
Validates:
1. Dataset registry catalogs (DexGraspNet, DexYCB, ARCTIC, GRAB).
2. YCB CAD object generation with correct masses and dimensions.
3. Synthetic and real HOI sequence construction.
4. MuJoCo compilation and physics contact verification.
"""

import os
import pytest
import numpy as np
from src.data_connectors.hoi_dataset_connector import (
    HOIDatasetRegistry,
    YCBObjectCADLibrary,
    HOIDatasetConnector,
    HOISequence,
)


def test_hoi_dataset_registry():
    datasets = HOIDatasetRegistry.list_datasets()
    assert "dex_grasp_net" in datasets
    assert "dex_ycb" in datasets
    assert "arctic" in datasets
    assert "grab" in datasets

    info = HOIDatasetRegistry.get_info("dex_ycb")
    assert info["num_objects"] == 20
    assert "MANO" in info["modalities"]


def test_ycb_cad_library_padlock():
    mesh = YCBObjectCADLibrary.get_object_mesh("padlock_master_lock_3")
    assert mesh is not None
    assert len(mesh.vertices) > 50
    assert mesh.metadata["mass_kg"] == 0.195
    assert mesh.metadata["friction"] == 0.40


def test_ycb_cad_library_all_objects():
    for obj_id in YCBObjectCADLibrary.SPECS.keys():
        mesh = YCBObjectCADLibrary.get_object_mesh(obj_id)
        assert mesh is not None
        assert mesh.volume > 0.0
        assert mesh.metadata["mass_kg"] > 0.0


def test_hoi_sequence_creation():
    connector = HOIDatasetConnector()
    seq = connector.create_synthetic_hoi_sequence(
        action_name="test_pinch",
        object_id="padlock_master_lock_3",
        num_frames=30,
        fps=30,
    )
    assert isinstance(seq, HOISequence)
    assert seq.num_frames == 30
    assert seq.object_mass_kg == 0.195
    assert seq.hand_poses.shape == (30, 45)
    assert seq.hand_translations.shape == (30, 3)
    assert seq.object_trajectory_6d.shape == (30, 7)


def test_mujoco_compilation_and_physics():
    connector = HOIDatasetConnector()
    seq = connector.create_synthetic_hoi_sequence(
        action_name="test_sim",
        object_id="padlock_master_lock_3",
        num_frames=15,
        fps=30,
    )
    res = connector.run_physics_validation(seq)
    assert "sequence_id" in res
    assert "feasibility_score_percent" in res
    assert "max_contact_force_N" in res
    assert res["physical_status"] in ["PASS", "REJECTED"]
