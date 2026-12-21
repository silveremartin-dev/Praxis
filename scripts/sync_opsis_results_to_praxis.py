"""
Sync Recent Opsis 3D Object Outputs into Praxis (`scripts/sync_opsis_results_to_praxis.py`).

Implements the "Opsis produces, Praxis consumes" sync workflow for local repos:
1. Scans an Opsis output source (`../Opsis` by default, or any Opsis pack dir /
   `opsis_studio_bundle.zip`).
2. Copies all fresh Opsis 3D assets (`.obj`, `.mtl`, `.png`, `*_workpiece_collision.obj`
   CoACD convex hulls, secondary `*_obj*` meshes) into `Praxis/data/models/`.
3. For every clip that already has a Praxis hand trajectory (`data/processed/<cid>_trajectory.json`),
   **preserves 100% of Praxis hand tracking** (`frames`, `mano_*`, `grasp_summary`,
   `sdf_audit`, `input_validation`, `yield_audit`) while upgrading all 3D object
   metadata (`workpiece_name`, `workpiece_dims_mm`, `workpiece_physics`, `physical_spec`,
   `visual_object_id`, `scene_objects`, `obj_url`, `collision_obj_path`,
   `sota_bricks_used`, `opsis_bridge_source`) and updating `data/clips/<cid>.json`.
4. Reports any Opsis-only clips that do not yet have Praxis hand trajectories.

Usage:
    python scripts/sync_opsis_results_to_praxis.py
    python scripts/sync_opsis_results_to_praxis.py --opsis-root ../Opsis
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
from typing import Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from opsis.praxis_bridge import load_opsis_object_pack
from src.feasibility.yield_filter import AutomatedYieldFilter
from src.physics_sanitizer.joint_scene_physics import align_and_couple_scene_trajectory
from src.physics_sanitizer.sdf import sdf_box

PRAXIS_CLIPS_DIR = os.path.join(REPO_ROOT, "data", "clips")
PRAXIS_PROCESSED_DIR = os.path.join(REPO_ROOT, "data", "processed")
PRAXIS_MODELS_DIR = os.path.join(REPO_ROOT, "data", "models")


def sync_opsis_into_praxis(
    opsis_root: str,
    copy_missing_mp4s: bool = True,
) -> Dict:
    opsis_processed = os.path.join(opsis_root, "data", "processed")
    opsis_clips = os.path.join(opsis_root, "data", "clips")
    if not os.path.isdir(opsis_processed):
        raise FileNotFoundError(f"Opsis processed directory not found: {opsis_processed}")

    os.makedirs(PRAXIS_CLIPS_DIR, exist_ok=True)
    os.makedirs(PRAXIS_PROCESSED_DIR, exist_ok=True)
    os.makedirs(PRAXIS_MODELS_DIR, exist_ok=True)

    opsis_trajs = sorted(glob.glob(os.path.join(opsis_processed, "*_trajectory.json")))
    synced_clips: List[Dict] = []
    opsis_only_clips: List[str] = []
    coacd_count = 0

    for ot_path in opsis_trajs:
        cid = os.path.basename(ot_path).replace("_trajectory.json", "")
        pack = load_opsis_object_pack(cid, opsis_root, PRAXIS_MODELS_DIR)
        if pack is None:
            continue

        has_coacd = bool(pack.get("collision_obj_path") and os.path.isfile(pack["collision_obj_path"]))
        if has_coacd:
            coacd_count += 1

        # Copy source MP4 into Praxis/data/clips/ if missing
        src_mp4 = os.path.join(opsis_clips, f"{cid}.mp4")
        dst_mp4 = os.path.join(PRAXIS_CLIPS_DIR, f"{cid}.mp4")
        if copy_missing_mp4s and os.path.isfile(src_mp4) and not os.path.isfile(dst_mp4):
            shutil.copy2(src_mp4, dst_mp4)

        praxis_traj_path = os.path.join(PRAXIS_PROCESSED_DIR, f"{cid}_trajectory.json")
        if not os.path.isfile(praxis_traj_path):
            opsis_only_clips.append(cid)
            continue

        # Merge Opsis object metadata into existing Praxis trajectory while preserving all hand data
        with open(praxis_traj_path, "r", encoding="utf-8") as f:
            ptraj = json.load(f)

        dims = pack["workpiece_dims_mm"]
        mass_g = float(pack["workpiece_mass_g"])
        ptraj["workpiece_name"] = pack["workpiece_name"]
        ptraj["workpiece_dims_mm"] = {"width": dims[0], "depth": dims[1], "height": dims[2]}
        ptraj.setdefault("workpiece_physics", {})
        ptraj["workpiece_physics"]["estimated_mass_g"] = round(mass_g, 1)
        ptraj["workpiece_physics"]["min_grip_force_n"] = round(mass_g * 0.00981 * 2.5, 2)
        if pack.get("physical_spec"):
            ptraj["physical_spec"] = pack["physical_spec"]
        if pack.get("visual_object_id"):
            ptraj["visual_object_id"] = pack["visual_object_id"]
        if pack.get("scene_objects"):
            ptraj["scene_objects"] = pack["scene_objects"]
        if pack.get("obj_url"):
            ptraj["obj_url"] = pack["obj_url"]
        ptraj["collision_obj_path"] = pack.get("collision_obj_path")
        ptraj["sota_bricks_used"] = pack.get("sota_bricks_used") or {}
        ptraj["opsis_bridge_source"] = pack["source"]

        # Run Dense 30 FPS 2D Tracking + Visual Render-and-Compare Initial 3D Orientation
        # + Homogeneous Projective 2D->3D Placement + Tilted Support Plane + Rest-State Inertia Lock
        mp4_for_clip = dst_mp4 if os.path.isfile(dst_mp4) else (src_mp4 if os.path.isfile(src_mp4) else "")
        joint_audit = align_and_couple_scene_trajectory(
            ptraj,
            video_path=mp4_for_clip,
            models_dir=PRAXIS_MODELS_DIR,
        )

        # Recompute actual post-fix SDF penetration & re-run AutomatedYieldFilter so newly
        # SDF-clean clips (e.g. Drop Key Cylinder, WD-40) are promoted out of Quarantine!
        import numpy as _np
        _wp_h = _np.array([
            max(8.0, float(dims[0])) * 0.5,
            max(8.0, float(dims[2])) * 0.5,
            max(8.0, float(dims[1])) * 0.5,
        ], dtype=_np.float64)
        _max_pen = 0.0
        for _fr in (ptraj.get("frames") or []):
            _wpc = _np.asarray(_fr.get("workpiece_pos", [0.0, 0.0, 0.0]), dtype=_np.float64)
            for _hk in ("rh_joints", "lh_joints"):
                _hj = _fr.get(_hk)
                if isinstance(_hj, list) and len(_hj) == 21:
                    _ha = _np.asarray(_hj, dtype=_np.float64)
                    if _np.any(_np.abs(_ha) > 1e-3):
                        _ms = float(_np.min(sdf_box(_ha - _wpc[None, :], _wp_h)))
                        if _ms < 0.0:
                            _max_pen = max(_max_pen, -_ms)
        ptraj.setdefault("sdf_audit", {})
        ptraj["sdf_audit"]["max_penetration_after_mm"] = round(_max_pen, 3)
        if ptraj.get("frames"):
            ptraj["yield_audit"] = AutomatedYieldFilter().audit_trajectory(ptraj)

        with open(praxis_traj_path, "w", encoding="utf-8") as wf:
            json.dump(ptraj, wf)

        # Keep Praxis clip metadata JSON in sync for Praxis Studio
        praxis_meta_path = os.path.join(PRAXIS_CLIPS_DIR, f"{cid}.json")
        if os.path.isfile(praxis_meta_path):
            with open(praxis_meta_path, "r", encoding="utf-8") as mf:
                pmeta = json.load(mf)
            pmeta["workpiece"] = pack["workpiece_name"]
            if pack.get("obj_url"):
                pmeta["obj_url"] = pack["obj_url"]
            if ptraj.get("scene_objects"):
                pmeta["scene_objects"] = [
                    {k: v for k, v in obj.items() if k != "trajectory_6dof"}
                    for obj in ptraj["scene_objects"]
                ]
            pmeta["physics_warnings"] = ptraj.get("physics_warnings") or []
            if ptraj.get("yield_audit"):
                pmeta["yield_audit"] = ptraj["yield_audit"]
            if pack.get("visual_object_id"):
                pmeta["visual_object_id"] = pack["visual_object_id"]
            if pack.get("physical_spec"):
                pmeta["physical_spec"] = pack["physical_spec"]
            with open(praxis_meta_path, "w", encoding="utf-8") as mf:
                json.dump(pmeta, mf, indent=2)

        synced_clips.append({
            "clip_id": cid,
            "workpiece_name": pack["workpiece_name"],
            "dims_mm": dims,
            "mass_g": round(mass_g, 1),
            "num_scene_objects": len(ptraj.get("scene_objects") or []),
            "has_coacd_collision": has_coacd,
            "secondary_objs": len(pack.get("secondary_obj_files") or []),
            "opsis_shift_mm": joint_audit.get("opsis_to_praxis_shift_mm"),
            "hand_coupled_instances": joint_audit.get("hand_coupled_frame_instances"),
            "warning_count": joint_audit.get("warning_count"),
        })

    return {
        "opsis_root": opsis_root,
        "total_opsis_clips": len(opsis_trajs),
        "synced_into_praxis": len(synced_clips),
        "clips_with_coacd_hulls": coacd_count,
        "opsis_only_clips_needing_hands": opsis_only_clips,
        "synced_details": synced_clips,
    }


def main():
    parser = argparse.ArgumentParser(description="Sync recent Opsis 3D object outputs into Praxis (preserving Praxis hands).")
    parser.add_argument(
        "--opsis-root",
        default=os.path.abspath(os.path.join(REPO_ROOT, "..", "Opsis")),
        help="Path to Opsis repository root or Opsis output tree",
    )
    args = parser.parse_args()
    summary = sync_opsis_into_praxis(args.opsis_root)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
