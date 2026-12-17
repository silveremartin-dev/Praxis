"""
Constrained Robot Hand Kinematic Retargeter (`src/feasibility/robot_hand_retargeter.py`).

Projects 21-joint human 3D hand trajectories into actuator-limited robot hand joint
commands (`q_rad` for 5-finger dexterous hands or `aperture_mm` for parallel jaw grippers),
strictly enforcing every hardware constraint from `src/studio/robot_specs.py`:
- Joint angle limits (`joint_limits_deg`)
- Motor angular velocity limits (`max_joint_velocity_rad_s`)
- Closing speed (`max_closing_speed_mm_s`) & payload/pinch force margins (`max_pinch_force_n`)
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.studio.robot_specs import get_robot_spec

# Human 21-joint finger chains: (MCP, PIP, DIP, TIP)
_HUMAN_FINGER_CHAINS = {
    "Thumb": (1, 2, 3, 4),
    "Index": (5, 6, 7, 8),
    "Middle": (9, 10, 11, 12),
    "Ring": (13, 14, 15, 16),
    "Pinky": (17, 18, 19, 20),
}


def _angle_deg_between(v1: np.ndarray, v2: np.ndarray) -> float:
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-5 or n2 < 1e-5:
        return 0.0
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_a)))


def retarget_human_to_robot_hand(
    human_21_mm: np.ndarray,
    robot_id: str,
    prev_q_rad: Optional[np.ndarray] = None,
    dt: float = 1.0 / 30.0,
) -> Tuple[np.ndarray, Dict]:
    """
    Retargets one 21-joint human hand pose `(21, 3)` mm onto the target robot embodiment
    (`unitree_h1`, `tesla_optimus`, `aloha_viperx`, `franka_panda`) while strictly clamping
    joint limits and motor velocities.
    Returns `(q_rad_or_mm, diagnostics_dict)`.
    """
    spec = get_robot_spec(robot_id)
    if spec is None:
        raise ValueError(f"Unknown robot_id: {robot_id}")

    pts = np.asarray(human_21_mm, dtype=np.float64)
    if pts.shape != (21, 3) or not np.any(np.abs(pts) > 1e-3):
        n_q = sum(len(f.joint_limits_deg) for f in spec.fingers)
        return np.zeros(n_q, dtype=np.float64), {"valid": False, "vel_utilization": 0.0}

    is_parallel = "Parallel" in spec.hand_type
    if is_parallel:
        # Parallel 2-jaw gripper (Franka Panda / ALOHA ViperX): map thumb-index aperture -> symmetric jaw stroke
        aperture_mm = float(np.linalg.norm(pts[4] - pts[8]))
        max_stroke = float(spec.fingers[0].joint_limits_deg[0][1])  # mm per jaw
        half_stroke = float(np.clip(0.5 * aperture_mm, 0.0, max_stroke))
        q = np.array([half_stroke, half_stroke], dtype=np.float64)
        vel_util = 0.0
        if prev_q_rad is not None and len(prev_q_rad) == 2:
            max_step = spec.max_closing_speed_mm_s * 0.5 * dt
            delta = q - prev_q_rad
            step = float(np.max(np.abs(delta)))
            vel_util = step / max(max_step, 1e-6)
            if step > max_step and step > 1e-6:
                q = prev_q_rad + np.clip(delta, -max_step, max_step)
        return q, {
            "valid": True,
            "mode": "parallel_jaw_mm",
            "aperture_mm": round(float(q[0] + q[1]), 2),
            "vel_utilization": round(float(min(vel_util, 2.0)), 3),
        }

    # 5-finger anthropomorphic dexterous hand (Unitree H1 Inspire / Tesla Optimus Gen-2)
    q_list: List[float] = []
    vel_limits: List[float] = []
    wrist = pts[0]
    for fspec in spec.fingers:
        chain = _HUMAN_FINGER_CHAINS.get(fspec.name, (5, 6, 7, 8))
        j0, j1, j2, j3 = chain
        v_palm = pts[j0] - wrist
        v_prox = pts[j1] - pts[j0]
        v_mid = pts[j2] - pts[j1]
        v_dist = pts[j3] - pts[j2]
        raw_angles_deg = [
            _angle_deg_between(v_palm, v_prox),
            _angle_deg_between(v_prox, v_mid),
            _angle_deg_between(v_mid, v_dist),
        ]
        for k, lim in enumerate(fspec.joint_limits_deg):
            ang = raw_angles_deg[min(k, len(raw_angles_deg) - 1)]
            clamped_deg = float(np.clip(ang, lim[0], lim[1]))
            q_list.append(float(np.radians(clamped_deg)))
            vel_limits.append(float(fspec.max_joint_velocity_rad_s))

    q_arr = np.asarray(q_list, dtype=np.float64)
    vel_lim_arr = np.asarray(vel_limits, dtype=np.float64)
    vel_util = 0.0
    if prev_q_rad is not None and len(prev_q_rad) == len(q_arr):
        max_step = vel_lim_arr * dt
        delta = q_arr - prev_q_rad
        vel_util = float(np.max(np.abs(delta) / np.maximum(max_step, 1e-6)))
        q_arr = prev_q_rad + np.clip(delta, -max_step, max_step)

    return q_arr, {
        "valid": True,
        "mode": "dexterous_rad",
        "vel_utilization": round(float(min(vel_util, 2.0)), 3),
    }


def audit_robot_hand_trajectory(
    frames: List[Dict],
    robot_id: str,
    object_mass_g: float = 195.0,
    friction_coeff: float = 0.45,
    fps: float = 30.0,
) -> Dict:
    """
    Retargets an entire clip trajectory onto `robot_id` and audits:
    - Motor velocity feasibility (% frames within `max_joint_velocity_rad_s`)
    - Payload & pinch force feasibility (`required_grip_n <= max_grasp_force_n`)
    """
    spec = get_robot_spec(robot_id)
    if spec is None:
        raise ValueError(f"Unknown robot_id: {robot_id}")

    dt = 1.0 / max(fps, 1.0)
    prev_q = None
    vel_utils: List[float] = []
    q_seq: List[List[float]] = []

    for f in frames:
        j = f.get("rh_joints") or f.get("lh_joints") or f.get("mocap_rh_joints")
        if not j or len(j) != 21:
            continue
        q, diag = retarget_human_to_robot_hand(np.asarray(j, dtype=np.float64), robot_id, prev_q, dt=dt)
        if diag.get("valid"):
            prev_q = q
            vel_utils.append(float(diag["vel_utilization"]))
            q_seq.append(np.round(q, 4).tolist())

    req_grip_n = round(float(object_mass_g) * 0.00981 / max(friction_coeff, 0.15) * 1.5, 2)
    payload_ok = (object_mass_g / 1000.0) <= spec.payload_capacity_kg
    force_ok = req_grip_n <= spec.max_grasp_force_n
    vel_feasible_ratio = float(np.mean([v <= 1.0 for v in vel_utils])) if vel_utils else 0.0

    return {
        "robot_id": robot_id,
        "robot_name": spec.robot_name,
        "mesh_status": spec.mesh_status,
        "urdf_source_url": spec.urdf_source_url,
        "retargeted_frames": len(q_seq),
        "vel_feasible_ratio": round(vel_feasible_ratio, 4),
        "peak_vel_utilization": round(max(vel_utils) if vel_utils else 0.0, 3),
        "required_grip_force_n": req_grip_n,
        "max_grasp_force_n": spec.max_grasp_force_n,
        "payload_ok": bool(payload_ok),
        "force_ok": bool(force_ok),
        "feasible": bool(payload_ok and force_ok and vel_feasible_ratio >= 0.85),
    }
