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
