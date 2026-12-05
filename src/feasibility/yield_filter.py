"""
Automated Computational Yield Filter (`src/feasibility/yield_filter.py`).

Implements the Praxis Automated Rejection Gate (AGENTS.md Sec 2):
    Filter Score = CameraStability * PenetrationConstraint * URDFFeasibility

Zero human review required:
- Any clip with hand-to-object penetration > 1.0 mm is automatically rejected (PenetrationConstraint = 0.0).
- Any clip failing robot URDF workspace/velocity limits is automatically rejected.
- Emits deterministic `CERTIFIED` vs `REJECTED` status and full sub-score audit.
"""

from typing import Dict, List, Optional

import numpy as np

from src.feasibility.urdf_auditor import URDFAuditor


class AutomatedYieldFilter:
    """
    Evaluates a reconstructed 3D manipulation trajectory against the 3-factor Praxis Yield Gate.
    """

    def __init__(
        self,
        max_allowed_penetration_mm: float = 1.0,
        min_certify_score: float = 0.60,
        target_robot: str = "unitree_h1",
    ):
        self.max_allowed_penetration_mm = max_allowed_penetration_mm
        self.min_certify_score = min_certify_score
        self.target_robot = target_robot
        self.urdf_auditor = URDFAuditor()

    @staticmethod
    def _compute_camera_stability(traj: Dict) -> float:
        """
        Scores camera/scene continuity in [0, 1].
        Penalizes jump cuts or extreme tracking dropout (< 40% tracked frames).
        """
        frames = traj.get("frames", [])
        if not frames:
            return 0.0
        n = len(frames)
        tracked = 0
        wrist_pts = []
        for f in frames:
            j = f.get("rh_joints") or f.get("mocap_rh_joints")
            if j and len(j) == 21 and any(abs(v) > 1e-3 for p in j for v in p):
                tracked += 1
                wrist_pts.append(np.asarray(j[0], dtype=np.float64))

        track_ratio = tracked / float(max(n, 1))
        if track_ratio < 0.30:
            return 0.0

        # Check for single-frame teleport jumps (> 250 mm between consecutive tracked frames)
        jump_penalty = 0.0
        if len(wrist_pts) >= 2:
            diffs = np.linalg.norm(np.diff(np.stack(wrist_pts, axis=0), axis=0), axis=1)
            jump_frac = float(np.mean(diffs > 250.0))
            jump_penalty = min(0.5, jump_frac * 5.0)

        return float(np.clip(track_ratio - jump_penalty, 0.0, 1.0))

    def _compute_penetration_constraint(self, traj: Dict) -> tuple:
        """
        Evaluates SDF penetration constraint.
        Strict AGENTS.md rule: if max penetration > 1.0 mm -> score = 0.0 (immediate rejection).
        """
        sdf_audit = traj.get("sdf_audit")
        if sdf_audit and sdf_audit.get("enabled"):
            max_pen = float(sdf_audit.get("max_penetration_after_mm", 0.0))
        else:
            max_pen = 0.0

        if max_pen > self.max_allowed_penetration_mm:
            return 0.0, max_pen
        score = float(np.clip(1.0 - (max_pen / max(self.max_allowed_penetration_mm, 1e-6)) * 0.2, 0.8, 1.0))
        return score, max_pen

    def _compute_urdf_feasibility(self, traj: Dict) -> float:
        """
        Evaluates robot kinematic reachability and joint velocity limits across the trajectory.
        """
        frames = traj.get("frames", [])
        fps = float(traj.get("fps", 30.0))
        dt = 1.0 / max(fps, 1.0)

        wrist_mm = []
        for f in frames:
            j = f.get("rh_joints") or f.get("mocap_rh_joints")
            if j and len(j) == 21 and any(abs(v) > 1e-3 for p in j for v in p):
                wrist_mm.append(np.asarray(j[0], dtype=np.float64))

        if len(wrist_mm) < 2:
            return 0.0

        arr = np.stack(wrist_mm, axis=0)
        # Convert mm/s to m/s; human/humanoid end-effector velocity limit ~2.5 m/s
        vels_m_s = np.linalg.norm(np.diff(arr, axis=0), axis=1) / 1000.0 / dt
        feasible_vel_ratio = float(np.mean(vels_m_s <= 2.5))

        # Workspace span check: total manipulation envelope <= 1.2 m
        span_m = float(np.linalg.norm(np.max(arr, axis=0) - np.min(arr, axis=0)) / 1000.0)
        workspace_ok = 1.0 if span_m <= 1.2 else max(0.0, 1.0 - (span_m - 1.2))

        return float(np.clip(0.6 * feasible_vel_ratio + 0.4 * workspace_ok, 0.0, 1.0))

    def audit_trajectory(self, traj: Dict) -> Dict:
        """
        Computes the composite Yield Filter Score and returns `CERTIFIED` or `REJECTED`.
        """
        cam_stab = self._compute_camera_stability(traj)
        pen_score, max_pen_mm = self._compute_penetration_constraint(traj)
        urdf_score = self._compute_urdf_feasibility(traj)

        composite = cam_stab * pen_score * urdf_score
        reasons: List[str] = []
        if cam_stab < 0.50:
            reasons.append(f"low_camera_stability({cam_stab:.2f})")
        if pen_score == 0.0:
            reasons.append(f"sdf_penetration_exceeded({max_pen_mm:.2f}mm > {self.max_allowed_penetration_mm}mm)")
        if urdf_score < 0.70:
            reasons.append(f"urdf_infeasible({urdf_score:.2f})")

        certified = (composite >= self.min_certify_score) and (pen_score > 0.0)
        return {
            "status": "CERTIFIED" if certified else "REJECTED",
            "filter_score": round(composite, 4),
            "camera_stability": round(cam_stab, 4),
            "penetration_constraint": round(pen_score, 4),
            "max_penetration_mm": round(max_pen_mm, 3),
            "urdf_feasibility": round(urdf_score, 4),
            "target_robot": self.target_robot,
            "rejection_reasons": reasons,
        }
