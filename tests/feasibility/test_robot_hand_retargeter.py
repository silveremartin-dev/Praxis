"""Unit tests for Constrained Robot Hand Retargeting & Full-Scene MuJoCo 3.x Replay."""

import numpy as np

from src.feasibility.mujoco_verifier import MuJoCoVerifier
from src.feasibility.robot_hand_retargeter import (
    audit_robot_hand_trajectory,
    retarget_human_to_robot_hand,
)


def _sample_hand(flex: float = 0.0) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float64)
    for f_i, x_off in enumerate([-30.0, -15.0, 0.0, 15.0, 30.0]):
        base = 1 + f_i * 4
        for seg in range(4):
            y = (seg + 1) * 24.0 * np.cos(flex * seg * 0.4)
            z = (seg + 1) * 24.0 * np.sin(flex * seg * 0.4)
            pts[base + seg] = [x_off, y, z]
    return pts


def test_retarget_dexterous_and_parallel_hands_respect_limits():
    h0 = _sample_hand(0.0)
    h1 = _sample_hand(1.4)  # large sudden finger flex

    # Dexterous 5-finger hand (Unitree H1)
    q0, d0 = retarget_human_to_robot_hand(h0, "unitree_h1")
    q1, d1 = retarget_human_to_robot_hand(h1, "unitree_h1", prev_q_rad=q0, dt=1.0 / 30.0)
    assert d0["valid"] and d1["valid"]
    assert d1["mode"] == "dexterous_rad"
    assert len(q1) == 14
    # Velocity clamping must bound per-frame jump
    assert float(np.max(np.abs(q1 - q0))) <= (5.5 / 30.0 + 1e-4)

    # Parallel 2-jaw gripper (Franka Panda)
    qp, dp = retarget_human_to_robot_hand(h0, "franka_panda")
    assert dp["valid"] and dp["mode"] == "parallel_jaw_mm"
    assert len(qp) == 2
    assert 0.0 <= qp[0] <= 40.0


def test_full_scene_mujoco_replay_with_robot_audit():
    frames = []
    for i in range(30):
        h = _sample_hand(0.2 + 0.01 * i)
        frames.append({
            "rh_joints": h.tolist(),
            "workpiece_pos": [0.0, 40.0 + i * 1.5, 0.0],
            "workpiece_quat": [0.0, 0.0, 0.0, 1.0],
            "held_by": "RH",
        })
    traj = {
        "fps": 30.0,
        "workpiece_dims_mm": {"width": 40.0, "depth": 22.0, "height": 50.0},
        "workpiece_physics": {"estimated_mass_g": 195.0},
        "frames": frames,
    }
    audit = audit_robot_hand_trajectory(frames, robot_id="unitree_h1", object_mass_g=195.0)
    assert audit["feasible"] is True
    assert audit["force_ok"] is True

    sim = MuJoCoVerifier().simulate_full_scene_trajectory(
        scene_id="unit_test_scene", traj_data=traj, robot_id="unitree_h1", impulse_n=0.5
    )
    assert sim["is_dynamically_stable"] is True
    assert sim["grasp_survived"] is True
    assert sim["numerical_explosion_detected"] is False
    assert sim["total_frames"] > 0
