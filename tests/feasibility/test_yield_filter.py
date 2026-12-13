"""Unit tests for the Praxis Automated Computational Yield Filter (`src/feasibility/yield_filter.py`)."""

import numpy as np

from src.feasibility.yield_filter import AutomatedYieldFilter


def _make_traj(n_frames: int = 40, pen_mm: float = 0.0, step_mm: float = 2.0):
    frames = []
    for i in range(n_frames):
        pts = np.zeros((21, 3), dtype=np.float64)
        pts[:, 0] = i * step_mm
        pts[:, 1] = 20.0
        pts[:, 2] = 10.0
        frames.append({"rh_joints": pts.tolist()})
    return {
        "fps": 30.0,
        "frames": frames,
        "sdf_audit": {"enabled": True, "max_penetration_after_mm": pen_mm},
    }


def test_yield_filter_certifies_clean_trajectory():
    yf = AutomatedYieldFilter()
    res = yf.audit_trajectory(_make_traj(40, pen_mm=0.0, step_mm=3.0))
    assert res["status"] == "CERTIFIED"
    assert res["filter_score"] >= 0.90
    assert res["rejection_reasons"] == []


def test_yield_filter_rejects_sdf_penetration_over_1mm():
    yf = AutomatedYieldFilter()
    res = yf.audit_trajectory(_make_traj(40, pen_mm=2.5, step_mm=3.0))
    assert res["status"] == "REJECTED"
    assert res["penetration_constraint"] == 0.0
    assert res["filter_score"] == 0.0
    assert any("sdf_penetration_exceeded" in r for r in res["rejection_reasons"])


def test_yield_filter_rejects_bad_hand_pose_and_bad_object_model():
    yf = AutomatedYieldFilter()
    # Exploded hand skeleton (> 400 mm wrist-to-tip) + invalid workpiece dimensions
    traj = _make_traj(40, pen_mm=0.0, step_mm=3.0)
    for f in traj["frames"]:
        f["rh_joints"][12] = [500.0, 20.0, 10.0]  # impossible 50cm hand length
    traj["workpiece_dims_mm"] = {"width": 2.0, "depth": 2.0, "height": 2.0}
    traj["workpiece_physics"] = {"estimated_mass_g": 0.0}

    res = yf.audit_trajectory(traj)
    assert res["status"] == "REJECTED"
    assert any("low_hand_pose_quality" in r for r in res["rejection_reasons"])
    assert any("low_object_model_quality" in r for r in res["rejection_reasons"])
    assert len(res["output_checks"]) == 4
    assert any(c["key"] == "hand_pose_quality" and not c["passed"] for c in res["output_checks"])
    assert any(c["key"] == "object_model_quality" and not c["passed"] for c in res["output_checks"])
