"""
Unit tests for Universal Raw Dataset Ingestor & Reader (`src/data_connectors/raw_dataset_reader.py`).
"""

import os
import shutil
import pytest
import numpy as np

from src.data_connectors.raw_dataset_reader import (
    RawHO3DReader,
    RawDexYCBReader,
    RawGRABReader,
    convert_raw_to_praxis_trajectory,
    create_sample_ho3d_raw_fixture,
)


@pytest.fixture
def sample_ho3d_dir(tmp_path):
    output_dir = str(tmp_path / "ho3d_test_seq")
    create_sample_ho3d_raw_fixture(output_dir)
    return output_dir


def test_read_ho3d_sequence(sample_ho3d_dir):
    reader = RawHO3DReader()
    seq_data = reader.read_sequence(sample_ho3d_dir)

    assert seq_data["dataset"] == "HO3D_v3"
    assert seq_data["num_frames"] == 150
    assert seq_data["obj_name"] == "006_mustard_bottle"
    assert seq_data["cam_mat"].shape == (3, 3)

    f0 = seq_data["frames"][0]
    assert f0["joints_3d_mm"].shape == (21, 3)
    assert f0["obj_rot_mat"].shape == (3, 3)
    assert f0["obj_trans_mm"].shape == (3,)


def test_convert_raw_to_praxis_trajectory(sample_ho3d_dir):
    reader = RawHO3DReader()
    seq_data = reader.read_sequence(sample_ho3d_dir)

    praxis_traj = convert_raw_to_praxis_trajectory(seq_data, target_fps=30)
    assert praxis_traj["dataset"] == "HO3D_v3"
    assert praxis_traj["total_frames"] == 150
    assert praxis_traj["fps"] == 30

    frames = praxis_traj["frames"]
    assert len(frames) == 150
    assert len(frames[0]["rh_joints"]) == 21
    assert len(frames[0]["workpiece_pos"]) == 3
    assert len(frames[0]["workpiece_euler"]) == 3
