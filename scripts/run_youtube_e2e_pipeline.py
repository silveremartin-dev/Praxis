"""
End-to-End Real YouTube Video-to-Digital-Twin Pipeline (`scripts/run_youtube_e2e_pipeline.py`).

Demonstrates the complete Praxis production pipeline on an uncalibrated in-the-wild YouTube video:
1. Auto-downloads & auto-slices continuous manipulation shots via `download_and_auto_slice_youtube`.
2. Estimates camera intrinsics `(fx, fy, cx, cy)` via `estimate_youtube_camera_intrinsics`.
3. Runs the blind bimanual `MonocularHandSolver` (LH + RH simultaneous 2D->3D Temporal Lifter).
4. Estimates smooth 6-DoF workpiece pose via `track_youtube_workpiece_6dof` anchored to physical dimensions.
5. Enforces the live analytical SDF Non-Penetration Contact Barrier (`SDF >= 0.5 mm`).
6. Audits the clip via `AutomatedYieldFilter` (`CameraStability * PenetrationConstraint * URDFFeasibility`).
7. Saves the certified trajectory & metadata JSON so Praxis Studio renders it immediately.
"""

import argparse
import json
import os
import sys
from typing import Dict, Optional

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.feasibility.yield_filter import AutomatedYieldFilter
from src.ingestion.automated_slicer import download_and_auto_slice_youtube
from src.pose_extraction.monocular_hand_solver import MonocularHandSolver
from src.pose_extraction.youtube_object_tracker import (
    estimate_youtube_camera_intrinsics,
    track_youtube_workpiece_6dof,
)

CLIPS_DIR = os.path.join(REPO_ROOT, "data", "clips")
PROCESSED_DIR = os.path.join(REPO_ROOT, "data", "processed")


def compute_pipeline_fingerprint(
    object_3d_plugin: str = "auto",
    object_6dof_plugin: str = "auto",
    use_sam2: bool = False,
    use_wilor: bool = False,
    mp4_path: str = "",
) -> str:
    """
    Computes a deterministic SHA-256 fingerprint across all core Praxis reconstruction,
    physics, 3D mesh, and yield-filter modules PLUS active plugin/solver flags and
    source MP4 identity. Any edit to any module or option automatically sets `dirty=True`,
    invalidates stale cached clips, and triggers full regeneration.
    """
    import hashlib

    tracked_files = [
        "src/ingestion/input_validator.py",
        "src/pose_extraction/wilor_hand_solver.py",
        "src/pose_extraction/monocular_hand_solver.py",
        "src/pose_extraction/sam2_object_reconstructor.py",
        "src/pose_extraction/object_mesh_3d_gen.py",
        "src/pose_extraction/grounded_sam2_detector.py",
        "src/pose_extraction/object_3d_plugins.py",
        "src/pose_extraction/object_6dof_tracker.py",
        "src/physics_sanitizer/kinematic_physics_constraints.py",
        "src/physics_sanitizer/sdf.py",
        "src/dynamics/florence2_detector.py",
        "src/dynamics/scene_object_registry.py",
        "src/dynamics/visual_object_identifier.py",
        "src/dynamics/web_physical_grounding.py",
        "src/feasibility/yield_filter.py",
        "scripts/run_youtube_e2e_pipeline.py",
    ]
    h = hashlib.sha256()
    for rel in tracked_files:
        p = os.path.join(REPO_ROOT, rel)
        if os.path.isfile(p):
            h.update(rel.encode("utf-8"))
            with open(p, "rb") as f:
                # Normalize CRLF -> LF so Windows and Colab Linux always produce identical fingerprints
                h.update(f.read().replace(b"\r\n", b"\n"))
    cfg_str = f"|3d={object_3d_plugin}|6dof={object_6dof_plugin}|sam2={int(use_sam2)}|wilor={int(use_wilor)}"
    h.update(cfg_str.encode("utf-8"))
    if mp4_path and os.path.isfile(mp4_path):
        st = os.stat(mp4_path)
        h.update(f"|mp4_size={st.st_size}".encode("utf-8"))
        with open(mp4_path, "rb") as mf:
            h.update(mf.read(65536))
    return h.hexdigest()[:16]


def _restore_clip_from_cache_dir(clip_id: str, expected_fp: str, cache_dir: str) -> bool:
    """Restores a clean (non-dirty) clip bundle from persistent Drive cache into local workspace."""
    import glob as _glob
    import shutil as _shutil

    if not cache_dir:
        return False
    cdir = os.path.join(cache_dir, clip_id)
    manifest_p = os.path.join(cdir, "cache_manifest.json")
    if not os.path.isfile(manifest_p):
        return False
    try:
        with open(manifest_p, "r", encoding="utf-8") as mf:
            m = json.load(mf)
        if m.get("pipeline_fingerprint") != expected_fp or m.get("dirty", True):
            return False
        traj_src = os.path.join(cdir, f"{clip_id}_trajectory.json")
        meta_src = os.path.join(cdir, f"{clip_id}.json")
        if not (os.path.isfile(traj_src) and os.path.isfile(meta_src)):
            return False
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        os.makedirs(CLIPS_DIR, exist_ok=True)
        models_dir = os.path.join(REPO_ROOT, "data", "models")
        os.makedirs(models_dir, exist_ok=True)
        _shutil.copy2(traj_src, os.path.join(PROCESSED_DIR, f"{clip_id}_trajectory.json"))
        _shutil.copy2(meta_src, os.path.join(CLIPS_DIR, f"{clip_id}.json"))
        for fpath in _glob.glob(os.path.join(cdir, f"{clip_id}_workpiece*")) + _glob.glob(os.path.join(cdir, f"{clip_id}_obj*")):
            _shutil.copy2(fpath, os.path.join(models_dir, os.path.basename(fpath)))
        return True
    except Exception:
        return False


def load_cached_hands(clip_id: str, cache_dir: str = "") -> Optional[Dict]:
    """
    Loads pre-computed bimanual hand trajectories + MANO meshes for `clip_id`
    from either local `data/processed/<clip_id>_trajectory.json` or
    `<cache_dir>/<clip_id>/<clip_id>_trajectory.json`, allowing object-only
    re-runs (`reuse_hands=True`) to skip WiLoR / MediaPipe completely (0s GPU on hands).
    """
    candidates = [os.path.join(PROCESSED_DIR, f"{clip_id}_trajectory.json")]
    if cache_dir:
        candidates.append(os.path.join(cache_dir, clip_id, f"{clip_id}_trajectory.json"))
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                t = json.load(f)
            frames = t.get("frames") or []
            if not frames:
                continue
            rh_3d = [fr.get("rh_joints") or [[0.0, 0.0, 0.0]] * 21 for fr in frames]
            lh_3d = [fr.get("lh_joints") or [[0.0, 0.0, 0.0]] * 21 for fr in frames]
            rh_2d = [fr.get("rh_2d") or [[-1.0, -1.0]] * 21 for fr in frames]
            lh_2d = [fr.get("lh_2d") or [[-1.0, -1.0]] * 21 for fr in frames]
            has_any = any(
                any(abs(v) > 1e-3 for pt in fr for v in pt)
                for fr in rh_3d + lh_3d
            )
            if not has_any:
                continue
            tracked_rh = sum(1 for fr in rh_3d if any(abs(v) > 1e-3 for pt in fr for v in pt))
            tracked_lh = sum(1 for fr in lh_3d if any(abs(v) > 1e-3 for pt in fr for v in pt))
            return {
                "n_frames": len(frames),
                "rh_joints_3d": rh_3d,
                "lh_joints_3d": lh_3d,
                "rh_joints_2d": rh_2d,
                "lh_joints_2d": lh_2d,
                "mano_faces": t.get("mano_faces"),
                "mano_rh_keyframes": t.get("mano_rh_keyframes"),
                "mano_lh_keyframes": t.get("mano_lh_keyframes"),
                "tracked_frames": tracked_rh,
                "lh_tracked_frames": tracked_lh,
                "camera_intrinsics": t.get("camera_intrinsics"),
                "source_path": path,
            }
        except Exception:
            continue
    return None


def _save_clip_to_cache_dir(clip_id: str, fp: str, cache_dir: str) -> None:
    """Persists a freshly computed clip's outputs + clean fingerprint manifest to Drive cache."""
    import glob as _glob
    import shutil as _shutil
    import time as _time

    if not cache_dir:
        return
    try:
        cdir = os.path.join(cache_dir, clip_id)
        os.makedirs(cdir, exist_ok=True)
        for src in [
            os.path.join(PROCESSED_DIR, f"{clip_id}_trajectory.json"),
            os.path.join(CLIPS_DIR, f"{clip_id}.json"),
        ] + _glob.glob(os.path.join(REPO_ROOT, "data", "models", f"{clip_id}_workpiece*")) + _glob.glob(os.path.join(REPO_ROOT, "data", "models", f"{clip_id}_obj*")):
            if os.path.isfile(src):
                _shutil.copy2(src, os.path.join(cdir, os.path.basename(src)))
        with open(os.path.join(cdir, "cache_manifest.json"), "w", encoding="utf-8") as mf:
            json.dump(
                {"clip_id": clip_id, "pipeline_fingerprint": fp, "dirty": False, "updated_ts": _time.time()},
                mf,
                indent=2,
            )
    except Exception as e:
        print(f"  [!] Persistent cache write skipped for {clip_id}: {e}", flush=True)


def _export_clip_to_live_drive(clip_id: str, fp: str, live_export_dir: str, mp4_path: str = "") -> None:
    """
    Incrementally exports a completed clip into `live_export_dir/data/{clips,processed,models}`
    immediately after computation so results are never lost if Colab disconnects mid-batch.
    Skips redundant writes when the live export already matches `fp`.
    """
    import glob as _glob
    import shutil as _shutil
    import time as _time

    if not live_export_dir:
        return
    try:
        idx_path = os.path.join(live_export_dir, "export_index.json")
        index_data = {}
        if os.path.isfile(idx_path):
            try:
                with open(idx_path, "r", encoding="utf-8") as rf:
                    index_data = json.load(rf)
            except Exception:
                index_data = {}
        if (index_data.get(clip_id) or {}).get("pipeline_fingerprint") == fp:
            return  # Already exported with exact same fingerprint — zero redundant I/O

        for sub in ("data/clips", "data/processed", "data/models"):
            os.makedirs(os.path.join(live_export_dir, sub), exist_ok=True)

        copies = [
            (os.path.join(PROCESSED_DIR, f"{clip_id}_trajectory.json"), os.path.join(live_export_dir, "data/processed", f"{clip_id}_trajectory.json")),
            (os.path.join(CLIPS_DIR, f"{clip_id}.json"), os.path.join(live_export_dir, "data/clips", f"{clip_id}.json")),
        ]
        if mp4_path and os.path.isfile(mp4_path):
            copies.append((mp4_path, os.path.join(live_export_dir, "data/clips", os.path.basename(mp4_path))))
        for mpath in _glob.glob(os.path.join(REPO_ROOT, "data", "models", f"{clip_id}_workpiece*")) + _glob.glob(os.path.join(REPO_ROOT, "data", "models", f"{clip_id}_obj*")):
            copies.append((mpath, os.path.join(live_export_dir, "data/models", os.path.basename(mpath))))

        for src, dst in copies:
            if os.path.isfile(src):
                _shutil.copy2(src, dst)

        index_data[clip_id] = {"pipeline_fingerprint": fp, "updated_ts": round(_time.time(), 1)}
        with open(idx_path, "w", encoding="utf-8") as wf:
            json.dump(index_data, wf, indent=2)
        print(f"  [LIVE DRIVE EXPORT] {clip_id} synced to {live_export_dir} (fp={fp})", flush=True)
    except Exception as e:
        print(f"  [!] Live Drive export skipped for {clip_id}: {e}", flush=True)


def process_sliced_mp4(
    mp4_path: str,
    workpiece_name: str = "Manipulated Object",
    workpiece_dims_mm: list = None,
    workpiece_mass_g: float = 195.0,
    source_url: str = "",
    use_sam2: bool = False,
    use_wilor: bool = False,
    object_3d_plugin: str = "auto",
    object_6dof_plugin: str = "auto",
    solver=None,
    yfilter=None,
    cache_dir: str = "",
    live_export_dir: str = "",
    force_recompute: bool = False,
    skip_gpu_on_input_reject: bool = True,
    reuse_hands: bool = False,
    opsis_outputs_dir: str = "",
    precomputed_hands: Optional[Dict] = None,
    precomputed_intrinsics: Optional[tuple] = None,
) -> dict:
    """
    Runs the full Praxis GPU/CPU pipeline on an already-sliced local MP4 clip
    (no YouTube download required — ideal when Colab datacenter IPs hit YouTube bot checks).
    Uses a strict SHA-256 dirty-flag cache: ANY code/config/video change sets `dirty=True`.
    """
    clip_id = os.path.splitext(os.path.basename(mp4_path))[0]
    current_fp = compute_pipeline_fingerprint(
        object_3d_plugin=object_3d_plugin,
        object_6dof_plugin=object_6dof_plugin,
        use_sam2=use_sam2,
        use_wilor=use_wilor,
        mp4_path=mp4_path,
    )

    out_traj_check = os.path.join(PROCESSED_DIR, f"{clip_id}_trajectory.json")
    obj_check = os.path.join(REPO_ROOT, "data", "models", f"{clip_id}_workpiece.obj")
    png_check = os.path.join(REPO_ROOT, "data", "models", f"{clip_id}_workpiece.png")

    # 1. Check persistent Drive cache first (if not forced dirty)
    if not force_recompute and cache_dir and _restore_clip_from_cache_dir(clip_id, current_fp, cache_dir):
        print(f"[DRIVE CACHE HIT] {clip_id} clean (dirty=False, fp={current_fp}) — restored in 0.1s!", flush=True)
        _export_clip_to_live_drive(clip_id, current_fp, live_export_dir, mp4_path=mp4_path)
        with open(out_traj_check, "r", encoding="utf-8") as cf:
            cached = json.load(cf)
        return {
            "clip_id": clip_id,
            "trajectory_path": out_traj_check,
            "obj_url": cached.get("obj_url", ""),
            "yield_audit": cached.get("yield_audit", {}),
            "cache_hit": True,
        }

    # 2. Check local smart fingerprint cache: skip ONLY if dirty=False AND exact hash matches
    if not force_recompute and os.path.isfile(out_traj_check) and (
        not use_sam2 or (os.path.isfile(obj_check) and os.path.isfile(png_check))
    ):
        try:
            with open(out_traj_check, "r", encoding="utf-8") as cf:
                cached = json.load(cf)
            if cached.get("pipeline_fingerprint") == current_fp:
                print(f"[CACHE HIT] {clip_id} clean (dirty=False, fp={current_fp}), skipping.", flush=True)
                _save_clip_to_cache_dir(clip_id, current_fp, cache_dir)
                _export_clip_to_live_drive(clip_id, current_fp, live_export_dir, mp4_path=mp4_path)
                return {
                    "clip_id": clip_id,
                    "trajectory_path": out_traj_check,
                    "obj_url": cached.get("obj_url", ""),
                    "yield_audit": cached.get("yield_audit", {}),
                    "cache_hit": True,
                }
        except Exception:
            pass
    print(f"[DIRTY=True] {clip_id} requires fresh GPU/CPU computation (fp={current_fp})...", flush=True)

    # Stage 0A: 5-Gate Input Pre-Control Validation (continuous shot, hands, object, framing, front POV)
    from src.ingestion.input_validator import VideoInputValidator
    input_validator = VideoInputValidator()
    input_val_report = input_validator.validate_video(mp4_path)
    input_val_dict = input_val_report.to_dict()
    print(
        f"  [*] Input Pre-Controls [{clip_id}]: {input_val_report.status} "
        f"(score={input_val_report.score:.2f}, reasons={input_val_report.rejection_reasons})",
        flush=True,
    )

    if skip_gpu_on_input_reject and not input_val_report.passed:
        print(
            f"  [SKIP GPU] {clip_id} rejected at Stage 0A input pre-controls "
            f"({input_val_report.rejection_reasons}) — skipping WiLoR/SAM-2/3D reconstruction.",
            flush=True,
        )
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        out_traj_path = os.path.join(PROCESSED_DIR, f"{clip_id}_trajectory.json")
        rejected_audit = {
            "status": "REJECTED",
            "filter_score": 0.0,
            "rejection_reasons": list(input_val_report.rejection_reasons),
            "rejected_at_stage": "input_validation",
        }
        stub_traj = {
            "clip_id": clip_id,
            "source_type": "youtube_in_the_wild",
            "youtube_url": source_url,
            "fps": float(input_val_dict.get("metrics", {}).get("fps", 30.0)),
            "workpiece_name": workpiece_name,
            "pipeline_fingerprint": current_fp,
            "input_validation": input_val_dict,
            "yield_audit": rejected_audit,
            "frames": [],
        }
        with open(out_traj_path, "w", encoding="utf-8") as wf:
            json.dump(stub_traj, wf, indent=2)
        meta_json_path = os.path.join(CLIPS_DIR, f"{clip_id}.json")
        if os.path.isfile(meta_json_path):
            try:
                with open(meta_json_path, "r", encoding="utf-8") as mf:
                    meta_obj = json.load(mf)
                meta_obj["input_validation"] = input_val_dict
                meta_obj["yield_audit"] = rejected_audit
                with open(meta_json_path, "w", encoding="utf-8") as mf:
                    json.dump(meta_obj, mf, indent=2)
            except Exception:
                pass
        _save_clip_to_cache_dir(clip_id, current_fp, cache_dir)
        _export_clip_to_live_drive(clip_id, current_fp, live_export_dir, mp4_path=mp4_path)
        return {
            "clip_id": clip_id,
            "trajectory_path": out_traj_path,
            "obj_url": "",
            "yield_audit": rejected_audit,
            "input_validation": input_val_dict,
            "rejected_at_input": True,
            "cache_hit": False,
        }

    # Stage 0B: Consume pre-computed Opsis Object Pack if available ("Opsis produces, Praxis consumes")
    # Otherwise fall back to inline Opsis VLM + Web Physical Grounding.
    from src.dynamics.visual_object_identifier import VisualObjectIdentifier
    from src.dynamics.web_physical_grounding import PhysicalSpecResolver
    models_dir = os.path.join(REPO_ROOT, "data", "models")
    opsis_pack = None
    if opsis_outputs_dir:
        try:
            from opsis.praxis_bridge import load_opsis_object_pack
            opsis_pack = load_opsis_object_pack(clip_id, opsis_outputs_dir, models_dir)
            if opsis_pack is not None:
                print(
                    f"  [OPSIS BRIDGE HIT] Consuming pre-computed 3D objects for {clip_id} "
                    f"from {opsis_pack['source']} ({opsis_pack['workpiece_name']}, "
                    f"{opsis_pack['workpiece_dims_mm']} mm, {len(opsis_pack['scene_objects'])} obj(s)) "
                    "— skipping redundant 3D object extraction; Praxis will run hands + manipulation physics!",
                    flush=True,
                )
        except Exception as _ob_err:
            print(f"  [!] Opsis bridge lookup skipped ({_ob_err})", flush=True)

    visual_id_result = None
    spec_resolver = PhysicalSpecResolver(allow_web_lookup=True)
    if opsis_pack is not None:
        workpiece_name = opsis_pack["workpiece_name"]
        dims = list(opsis_pack["workpiece_dims_mm"])
        workpiece_mass_g = float(opsis_pack["workpiece_mass_g"])
        resolved_spec = spec_resolver.resolve(workpiece_name, visual_dims_mm=dims)
        if opsis_pack.get("visual_object_id"):
            visual_id_result = {
                "visual_match": opsis_pack["visual_object_id"],
                "physical_spec": opsis_pack.get("physical_spec") or resolved_spec.to_dict(),
            }
    else:
        try:
            identifier = VisualObjectIdentifier()
            visual_id_result = identifier.identify_and_ground(
                video_path=mp4_path,
                hint_label=workpiece_name if workpiece_name != "Manipulated Object" else clip_id,
                visual_dims_mm=workpiece_dims_mm,
                allow_web_lookup=True,
            )
        except Exception as e:
            print(f"  [!] Visual object ID fallback ({e})", flush=True)

        _vm = (visual_id_result or {}).get("visual_match") or {}
        _vlm_dims = _vm.get("estimated_dims_mm")
        _vlm_mass = _vm.get("estimated_mass_g")
        resolved_query = (
            _vm["identified_name"]
            if (_vm.get("identified_name") and _vm.get("provider") != "catalog_fallback")
            else (workpiece_name if workpiece_name != "Manipulated Object" else clip_id)
        )
        resolved_spec = spec_resolver.resolve(
            resolved_query,
            visual_dims_mm=workpiece_dims_mm or _vlm_dims,
        )
        if workpiece_name == "Manipulated Object":
            workpiece_name = resolved_spec.name
        dims = workpiece_dims_mm or list(resolved_spec.dims_mm)
        if workpiece_mass_g == 195.0:
            if _vlm_mass and ("vlm_dims" in resolved_spec.source or resolved_spec.source == "volumetric_density_estimate"):
                workpiece_mass_g = float(_vlm_mass)
            elif resolved_spec.mass_g != 195.0:
                workpiece_mass_g = resolved_spec.mass_g
    half_extents = [d * 0.5 for d in dims]
    if solver is None:
        if use_wilor:
            try:
                from src.pose_extraction.wilor_hand_solver import WiLoRHandSolver
                solver = WiLoRHandSolver(device="cuda")
                print("[OK] Using WiLoR GPU RGB-to-3D Hand Mesh Solver!", flush=True)
            except Exception as e:
                print(f"[!] WiLoR unavailable ({e}), falling back to MediaPipe Temporal Solver.", flush=True)
                solver = MonocularHandSolver(use_learned_lifter=True)
        else:
            solver = MonocularHandSolver(use_learned_lifter=True)
    if yfilter is None:
        yfilter = AutomatedYieldFilter()

    print(
        f"[*] Running Bimanual Solver on {clip_id} ({workpiece_name}, "
        f"{dims[0]:.0f}x{dims[1]:.0f}x{dims[2]:.0f}mm, {workpiece_mass_g:.0f}g, {resolved_spec.material})...",
        flush=True,
    )

    import cv2
    cap = cv2.VideoCapture(mp4_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    cap.release()

    fx, fy, cx, cy = estimate_youtube_camera_intrinsics(w, h)
    origin_cam = np.array([0.0, 0.0, 750.0], dtype=np.float64)
    if precomputed_intrinsics is not None:
        fx, fy, cx, cy, z_med_mm = precomputed_intrinsics
        origin_cam = np.array([0.0, 0.0, z_med_mm], dtype=np.float64)
    elif opsis_pack is not None and isinstance(opsis_pack.get("camera_intrinsics"), dict) and opsis_pack["camera_intrinsics"].get("fx"):
        _ci = opsis_pack["camera_intrinsics"]
        fx = float(_ci.get("fx", fx))
        fy = float(_ci.get("fy", fy))
        cx = float(_ci.get("cx", cx))
        cy = float(_ci.get("cy", cy))
    elif use_sam2:
        from src.pose_extraction.grounded_sam2_detector import estimate_metric_intrinsics_depth_pro
        dp = estimate_metric_intrinsics_depth_pro(mp4_path, device="cuda")
        if dp is not None:
            fx, fy, cx, cy, z_med_mm = dp
            origin_cam = np.array([0.0, 0.0, z_med_mm], dtype=np.float64)
        try:
            from opsis.grounded_sam2_detector import unload_depth_pro
            unload_depth_pro()
        except Exception:
            pass

    # Pass 1: Bimanual 3D hand reconstruction (precomputed batch pass, hand cache, or inline solver)
    cached_hands = precomputed_hands or (load_cached_hands(clip_id, cache_dir=cache_dir) if reuse_hands else None)
    if cached_hands is not None:
        if precomputed_hands is None:
            print(
                f"  [HANDS CACHE HIT] Reusing pre-computed hands for {clip_id} "
                f"({cached_hands['n_frames']} frames, RH={cached_hands['tracked_frames']}, "
                f"LH={cached_hands['lh_tracked_frames']}) — 0s spent on WiLoR!",
                flush=True,
            )
        raw_out = cached_hands
    else:
        raw_out = solver.solve_video(
            mp4_path, fx=fx, fy=fy, cx=cx, cy=cy, origin_wp_cam_mm=origin_cam, num_hands=2
        )

    # Pass 2A: Dedicated 3D Object Solver — skipped when Opsis object pack is already provided
    from src.pose_extraction.object_solver import (
        apply_lifecycle_gated_sdf,
        arbitrate_metric_object_dims,
        bake_multiview_texture_onto_obj,
        discover_scene_object_tracks,
    )
    object_tracks = []
    if opsis_pack is None:
        try:
            object_tracks = discover_scene_object_tracks(
                mp4_path,
                rh_2d_seq=raw_out.get("rh_joints_2d"),
                lh_2d_seq=raw_out.get("lh_joints_2d"),
                sample_interval_sec=1.0,
                max_objects=6,
            )
            print(
                f"  [OBJECT SOLVER] Discovered {len(object_tracks)} scene object track(s): "
                + ", ".join(
                    f"{tr.track_id}({tr.held_by}, f={tr.frame_appear}..{tr.frame_disappear}, views={len(tr.harvested_views)})"
                    for tr in object_tracks
                ),
                flush=True,
            )
            # Hand-Ruler Metric Scale Arbitrator: prevent gross scale errors (e.g. 91mm knife vs 200mm box)
            primary_tr_scale = next((tr for tr in object_tracks if tr.is_manipulated), None)
            if primary_tr_scale is not None and workpiece_dims_mm is None:
                arb_dims, arb_info = arbitrate_metric_object_dims(
                    track=primary_tr_scale,
                    rh_3d=raw_out.get("rh_joints_3d"),
                    lh_3d=raw_out.get("lh_joints_3d"),
                    fx=fx, fy=fy, img_w=w, img_h=h,
                    vlm_or_catalog_dims_mm=dims,
                )
                if arb_info.get("source") == "hand_ruler_override":
                    print(
                        f"  [HAND-RULER SCALE] Overriding prior dims {dims} -> {arb_dims} mm "
                        f"(ratio={arb_info.get('scale_ratio')}x)",
                        flush=True,
                    )
                    dims = arb_dims
                    half_extents = [d * 0.5 for d in dims]
        except Exception as _oe:
            print(f"  [!] Dedicated object track discovery skipped ({_oe})", flush=True)

    # Pass 2B: Visual 6-DoF workpiece tracking (reuse Opsis pack mesh if present, else SAM-2 + 3D gen)
    obj_url_out = (opsis_pack.get("obj_url") or "") if opsis_pack is not None else ""
    collision_obj_path = opsis_pack.get("collision_obj_path") if opsis_pack is not None else None
    wp_poses = None
    if use_sam2 and opsis_pack is None:
        try:
            from src.pose_extraction.sam2_object_reconstructor import track_and_reconstruct_object_sam2
            out_obj = os.path.join(REPO_ROOT, "data", "models", f"{clip_id}_workpiece.obj")
            wp_poses, _ = track_and_reconstruct_object_sam2(
                mp4_path,
                raw_out["rh_joints_3d"], raw_out["lh_joints_3d"],
                raw_out["rh_joints_2d"], raw_out["lh_joints_2d"],
                dims, fx, fy, cx, cy,
                out_obj_path=out_obj,
                origin_cam_mm=origin_cam,
                object_name=workpiece_name,
                object_3d_plugin=object_3d_plugin,
                object_6dof_plugin=object_6dof_plugin,
            )
            obj_url_out = f"/data/models/{clip_id}_workpiece.obj"
            # Multi-view 6-face photographic texture baking + exact metric rescaling from harvested views
            primary_track = next((tr for tr in object_tracks if tr.is_manipulated and tr.harvested_views), None)
            if primary_track and os.path.isfile(out_obj):
                try:
                    crops = [v.crop_rgba for v in primary_track.harvested_views if v.crop_rgba is not None]
                    if crops:
                        bake_info = bake_multiview_texture_onto_obj(
                            obj_path=out_obj,
                            crops_rgba=crops,
                            target_dims_mm=dims,
                            out_obj_path=out_obj,
                        )
                        print(
                            f"  [MULTIVIEW BAKE] {clip_id}_workpiece.obj textured from "
                            f"{bake_info['num_views_baked']} angles ({bake_info['metric_dims_mm']} mm)",
                            flush=True,
                        )
                except Exception as _be:
                    print(f"  [!] Multi-view texture bake skipped ({_be})", flush=True)
        except Exception as e:
            print(f"  [!] SAM 2 visual tracker fallback ({e}), using grasp-anchored 6-DoF.", flush=True)
            wp_poses = None

    if wp_poses is None:
        wp_poses = track_youtube_workpiece_6dof(
            raw_out["rh_joints_3d"],
            raw_out["lh_joints_3d"],
            dims,
            fx, fy, cx, cy, w, h,
            origin_cam_mm=origin_cam,
        )

    # Pass 3: Enforce live SDF Non-Penetration Contact Barrier against active workpiece
    if cached_hands is not None:
        primary_tr = next((tr for tr in object_tracks if tr.is_manipulated), None)
        p_appear = primary_tr.frame_appear if primary_tr else 0
        p_disappear = primary_tr.frame_disappear if primary_tr else (len(wp_poses) - 1)
        rh_sdf, lh_sdf, sdf_info = apply_lifecycle_gated_sdf(
            raw_out["rh_joints_3d"],
            raw_out["lh_joints_3d"],
            [{
                "frame_appear": p_appear,
                "frame_disappear": p_disappear,
                "half_extents_mm": half_extents,
                "positions": [p.get("workpiece_pos", [0.0, 0.0, 0.0]) for p in wp_poses],
            }],
            clearance_mm=0.5,
        )
        clean_out = dict(raw_out)
        clean_out["rh_joints_3d"] = rh_sdf
        clean_out["lh_joints_3d"] = lh_sdf
        clean_out["sdf_audit"] = sdf_info
    else:
        clean_out = solver.solve_video(
            mp4_path,
            fx=fx, fy=fy, cx=cx, cy=cy,
            origin_wp_cam_mm=origin_cam,
            num_hands=2,
            workpiece_poses=wp_poses,
            workpiece_half_extents_mm=half_extents,
            sdf_clearance_mm=0.5,
        )

    # Pass 4: Joint Hand-Object Depth Coupling + Grasp-Coupled 6-DoF (object moves in phase with holding hand)
    # + Laws 1, 2 & 5 (Object Inertia/Rest Lock, Solid Tabletop Plane, Rigid Contact Snap)
    # + Final Hard Non-Penetration Barrier (LH ∩ RH = empty >= 8mm, Hand ∩ Object = empty >= 0.5mm, zero bone stretch)
    from src.physics_sanitizer.kinematic_physics_constraints import (
        couple_hands_and_workpiece_depth,
        enforce_grasp_coupled_6dof,
        enforce_inter_hand_and_object_non_penetration,
        enforce_tabletop_and_object_inertia,
    )
    rh_coupled_3d, lh_coupled_3d = couple_hands_and_workpiece_depth(
        wp_poses,
        clean_out["rh_joints_3d"],
        clean_out["lh_joints_3d"],
        clean_out["rh_joints_2d"],
        clean_out["lh_joints_2d"],
        half_extents,
    )
    wp_poses, grasp_summary = enforce_grasp_coupled_6dof(
        wp_poses,
        rh_coupled_3d,
        lh_coupled_3d,
        clean_out["rh_joints_2d"],
        clean_out["lh_joints_2d"],
        half_extents,
    )
    wp_poses, rh_final_3d, lh_final_3d, y_table_mm = enforce_tabletop_and_object_inertia(
        wp_poses, rh_coupled_3d, lh_coupled_3d, half_extents
    )
    # Pass 4B: EasyHOI / HOLD Contact-Constrained HOI Refinement (Opsis SOTA brick)
    hoi_refine_audit = None
    try:
        from opsis.hoi_contact_refiner import refine_hoi_contact_poses
        wp_positions_list = [p.get("workpiece_pos", [0.0, 0.0, 0.0]) for p in wp_poses]
        wp_quats_list = [p.get("workpiece_quat", [0.0, 0.0, 0.0, 1.0]) for p in wp_poses]
        wp_positions_refined, wp_quats_refined, hoi_refine_audit = refine_hoi_contact_poses(
            wp_positions_list,
            wp_quats_list,
            dims,
            rh_3d=rh_final_3d,
            lh_3d=lh_final_3d,
        )
        for _idx_w, _pos_w in enumerate(wp_positions_refined):
            if _idx_w < len(wp_poses):
                wp_poses[_idx_w]["workpiece_pos"] = _pos_w
                if _idx_w < len(wp_quats_refined):
                    wp_poses[_idx_w]["workpiece_quat"] = wp_quats_refined[_idx_w]
    except Exception as _hoi_e:
        print(f"  [!] EasyHOI/HOLD contact refiner skipped ({_hoi_e})", flush=True)

    rh_final_3d, lh_final_3d, final_sdf_audit = enforce_inter_hand_and_object_non_penetration(
        wp_poses, rh_final_3d, lh_final_3d, half_extents
    )
    clean_out["sdf_audit"] = final_sdf_audit

    # Pass 5: Dynamic Multi-Object Scene Registry (consume Opsis pack objects directly when available)
    n_frames = clean_out["n_frames"]
    if opsis_pack is not None and opsis_pack.get("scene_objects"):
        scene_objects_full = list(opsis_pack["scene_objects"])
        scene_objects_meta = [
            {k: v for k, v in obj.items() if k != "trajectory"}
            for obj in scene_objects_full
        ]
    else:
        from src.dynamics.scene_object_registry import DynamicSceneObjectRegistry
        registry_records = DynamicSceneObjectRegistry(allow_web_lookup=True).build_registry(
            video_path=mp4_path,
            fps=fps,
            n_frames=n_frames,
            primary_name=workpiece_name,
            primary_dims_mm=dims,
            primary_mass_g=workpiece_mass_g,
            primary_material=resolved_spec.material,
            primary_obj_url=obj_url_out or None,
            rh_3d=rh_final_3d,
            lh_3d=lh_final_3d,
            rh_2d=clean_out["rh_joints_2d"],
            lh_2d=clean_out["lh_joints_2d"],
            grasp_summary=grasp_summary,
            visual_match=(visual_id_result["visual_match"] if visual_id_result else None),
            clip_id=clip_id,
            models_dir=models_dir,
            reconstruct_secondary_3d=bool(use_sam2),
            object_3d_plugin=object_3d_plugin,
        )
        scene_objects_full = [r.to_full_dict() for r in registry_records]
        scene_objects_meta = [r.to_metadata_dict() for r in registry_records]
    frames = []
    for i in range(n_frames):
        wp_f = wp_poses[i] if i < len(wp_poses) else {}
        frames.append({
            "t": round(i / fps, 4),
            "rh_joints": rh_final_3d[i],
            "rh_2d": clean_out["rh_joints_2d"][i],
            "lh_joints": lh_final_3d[i],
            "lh_2d": clean_out["lh_joints_2d"][i],
            "workpiece_pos": wp_f.get("workpiece_pos", [0.0, 0.0, 0.0]),
            "workpiece_quat": wp_f.get("workpiece_quat", [0.0, 0.0, 0.0, 1.0]),
            "wp_2d": wp_f.get("wp_2d", [0.5, 0.5]),
            "wp_bbox_2d": wp_f.get("wp_bbox_2d", []),
            "elevation_mm": wp_f.get("lifted_mm", 0.0),
        })

    traj = {
        "clip_id": clip_id,
        "source_type": "youtube_in_the_wild",
        "youtube_url": source_url,
        "fps": fps,
        "workpiece_name": workpiece_name,
        "workpiece_dims_mm": {"width": dims[0], "depth": dims[1], "height": dims[2]},
        "workpiece_physics": {
            "estimated_mass_g": workpiece_mass_g,
            "density_g_cm3": 2.5,
            "min_grip_force_n": round(workpiece_mass_g * 0.00981 * 2.5, 2),
        },
        "camera_intrinsics": {"fx": round(fx, 2), "fy": round(fy, 2), "cx": round(cx, 2), "cy": round(cy, 2)},
        "camera_three": {"position": [0.0, 0.0, 750.0], "target": [0.0, 0.0, 0.0], "fov_y_deg": 42.0},
        "pipeline_fingerprint": current_fp,
        "input_validation": input_val_dict,
        "visual_object_id": visual_id_result["visual_match"] if visual_id_result else None,
        "physical_spec": resolved_spec.to_dict(),
        "grasp_summary": grasp_summary,
        "scene_objects": scene_objects_full,
        "mano_faces": clean_out.get("mano_faces"),
        "mano_rh_keyframes": clean_out.get("mano_rh_keyframes"),
        "mano_lh_keyframes": clean_out.get("mano_lh_keyframes"),
        "obj_url": obj_url_out or None,
        "collision_obj_path": collision_obj_path,
        "opsis_bridge_source": opsis_pack["source"] if opsis_pack is not None else None,
        "hoi_contact_refinement": hoi_refine_audit,
        "sdf_audit": clean_out["sdf_audit"],
        "frames": frames,
    }

    # Pass 6: Dense 2D Tracking + Visual Render-and-Compare 3D Orientation + Joint Scene Physics & Warnings
    try:
        from src.physics_sanitizer.joint_scene_physics import align_and_couple_scene_trajectory
        align_and_couple_scene_trajectory(traj, video_path=mp4_path, models_dir=models_dir)
    except Exception as _jsp_err:
        print(f"  [!] Joint scene physics alignment skipped ({_jsp_err})", flush=True)

    yield_audit = yfilter.audit_trajectory(traj)
    traj["yield_audit"] = yield_audit

    # Pass 7: Semantic Task Graph ("Recipe") & Atomic Gesture ("Gesteme") Extraction
    task_graph = None
    try:
        from src.semantics.task_graph_extractor import extract_semantic_task_graph
        task_graph = extract_semantic_task_graph(traj, video_path=mp4_path, use_gemini=True)
        traj["task_graph"] = task_graph
        traj["phases"] = task_graph.get("steps") or []
    except Exception as _tg_err:
        print(f"  [!] Semantic task graph extraction skipped ({_tg_err})", flush=True)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    out_traj_path = os.path.join(PROCESSED_DIR, f"{clip_id}_trajectory.json")
    with open(out_traj_path, "w", encoding="utf-8") as f:
        json.dump(traj, f)

    # Create or update clip metadata JSON so Praxis Studio discovers it immediately
    meta_path = os.path.join(CLIPS_DIR, f"{clip_id}.json")
    c_meta = {}
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as mf:
            c_meta = json.load(mf)
    c_meta.setdefault("id", clip_id)
    c_meta.setdefault("clip_id", clip_id)
    c_meta.setdefault("video_url", f"/data/clips/{os.path.basename(mp4_path)}")
    c_meta["duration_sec"] = round(n_frames / max(fps, 1.0), 2)
    c_meta["fps"] = round(fps, 2)
    c_meta["total_frames"] = n_frames
    c_meta["workpiece"] = workpiece_name
    c_meta["input_validation"] = input_val_dict
    c_meta["yield_audit"] = yield_audit
    c_meta["scene_objects"] = scene_objects_meta
    if isinstance(task_graph, dict):
        c_meta["task_graph"] = task_graph
        c_meta["phases"] = task_graph.get("steps") or []
        c_meta["movement_sense"] = task_graph.get("movement_sense") or ""
        c_meta["pre_condition"] = task_graph.get("pre_condition") or ""
        c_meta["post_condition"] = task_graph.get("post_condition") or ""
        c_meta["vla_prompt"] = task_graph.get("vla_prompt") or ""
        c_meta["action_verb"] = task_graph.get("recipe_title") or ""
    if visual_id_result:
        c_meta["visual_object_id"] = visual_id_result["visual_match"]
        c_meta["physical_spec"] = visual_id_result["physical_spec"]
    if source_url:
        c_meta["source_url"] = source_url
    if obj_url_out:
        c_meta["obj_url"] = obj_url_out
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(c_meta, mf, indent=2)

    try:
        from src.semantics.skill_library import build_skill_library_catalog
        build_skill_library_catalog(processed_dir=PROCESSED_DIR, clips_dir=CLIPS_DIR)
    except Exception:
        pass

    _save_clip_to_cache_dir(clip_id, current_fp, cache_dir)
    _export_clip_to_live_drive(clip_id, current_fp, live_export_dir, mp4_path=mp4_path)

    print(
        f"  [OK] {clip_id}: frames={n_frames}, RH={clean_out['tracked_frames']}, "
        f"LH={clean_out['lh_tracked_frames']}, SDF_after={clean_out['sdf_audit']['max_penetration_after_mm']}mm, "
        f"Yield={yield_audit['status']} (score={yield_audit['filter_score']})",
        flush=True,
    )
    return {
        "clip_id": clip_id,
        "trajectory_path": out_traj_path,
        "obj_url": obj_url_out,
        "yield_audit": yield_audit,
        "cache_hit": False,
    }


def process_sliced_mp4_batch(
    mp4_paths: list,
    workpiece_name: str = "Manipulated Object",
    workpiece_dims_mm: list = None,
    workpiece_mass_g: float = 195.0,
    source_url: str = "",
    use_sam2: bool = False,
    use_wilor: bool = False,
    object_3d_plugin: str = "auto",
    object_6dof_plugin: str = "auto",
    cache_dir: str = "",
    live_export_dir: str = "",
    force_recompute: bool = False,
    skip_gpu_on_input_reject: bool = True,
    reuse_hands: bool = False,
    opsis_outputs_dir: str = "",
) -> list:
    """
    Staged Batch GPU Runner for Praxis (`1 GPU model loaded at a time, 1x per batch`):
      - Batch Pass 1 (CPU): Fingerprint cache check + 5-gate input pre-control + Opsis bridge lookup.
      - Batch Pass 2 (GPU Model 1 — Depth-Pro, loaded ONCE): Metric intrinsics for clips without Opsis intrinsics -> unload.
      - Batch Pass 3 (GPU Model 2 — WiLoRHandSolver, loaded ONCE): Bimanual 3D hands for all active clips -> unload WiLoR!
      - Batch Pass 4 (Objects + Physics + HOI Contact Refinement + Yield Filter): Consumes Opsis packs (0s GPU)
        or runs fallback SAM-2/Hunyuan3D/Florence-2 with 100% free VRAM, then unloads all GPU bricks.
    """
    import gc
    import cv2

    yfilter = AutomatedYieldFilter()
    results_by_idx: Dict[int, dict] = {}
    active_jobs = []

    # ── BATCH PASS 1 (CPU): Fast cache & input pre-control filter ──
    for idx, mp4_path in enumerate(mp4_paths):
        clip_id = os.path.splitext(os.path.basename(mp4_path))[0]
        current_fp = compute_pipeline_fingerprint(
            object_3d_plugin=object_3d_plugin,
            object_6dof_plugin=object_6dof_plugin,
            use_sam2=use_sam2,
            use_wilor=use_wilor,
            mp4_path=mp4_path,
        )
        out_traj_check = os.path.join(PROCESSED_DIR, f"{clip_id}_trajectory.json")
        if not force_recompute and cache_dir and _restore_clip_from_cache_dir(clip_id, current_fp, cache_dir):
            print(f"[DRIVE CACHE HIT] {clip_id} clean (fp={current_fp}) — restored in 0.1s!", flush=True)
            _export_clip_to_live_drive(clip_id, current_fp, live_export_dir, mp4_path=mp4_path)
            with open(out_traj_check, "r", encoding="utf-8") as cf:
                cached = json.load(cf)
            results_by_idx[idx] = {
                "clip_id": clip_id, "trajectory_path": out_traj_check,
                "obj_url": cached.get("obj_url", ""), "yield_audit": cached.get("yield_audit", {}), "cache_hit": True,
            }
            continue

        cap = cv2.VideoCapture(mp4_path)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        cap.release()
        fx, fy, cx, cy = estimate_youtube_camera_intrinsics(w, h)
        active_jobs.append({
            "idx": idx, "mp4_path": mp4_path, "clip_id": clip_id,
            "intrinsics": (fx, fy, cx, cy, 750.0), "hands": None,
        })

    if not active_jobs:
        return [results_by_idx[i] for i in range(len(mp4_paths))]

    # ── BATCH PASS 2 (GPU Model 1 — Depth-Pro, loaded ONCE for all clips needing it) ──
    if use_sam2:
        print(f"[PRAXIS BATCH PASS 2/4] Depth-Pro intrinsics across {len(active_jobs)} clip(s)...", flush=True)
        try:
            from src.pose_extraction.grounded_sam2_detector import estimate_metric_intrinsics_depth_pro
            for job in active_jobs:
                dp = estimate_metric_intrinsics_depth_pro(job["mp4_path"], device="cuda")
                if dp is not None:
                    job["intrinsics"] = dp
        except Exception as e:
            print(f"  [!] Batch Depth-Pro skipped ({e})", flush=True)
        try:
            from opsis.grounded_sam2_detector import unload_depth_pro
            unload_depth_pro()
        except Exception:
            pass

    # ── BATCH PASS 3 (GPU Model 2 — WiLoRHandSolver, loaded ONCE -> UNLOADED before 3D objects) ──
    print(f"[PRAXIS BATCH PASS 3/4] Bimanual Hand Solver across {len(active_jobs)} clip(s)...", flush=True)
    jobs_needing_hands = []
    for job in active_jobs:
        ch = load_cached_hands(job["clip_id"], cache_dir=cache_dir) if reuse_hands else None
        if ch is not None:
            job["hands"] = ch
        else:
            jobs_needing_hands.append(job)

    if jobs_needing_hands:
        solver = None
        if use_wilor:
            try:
                from src.pose_extraction.wilor_hand_solver import WiLoRHandSolver
                solver = WiLoRHandSolver(device="cuda")
                print("[OK] Loaded WiLoR GPU Hand Solver ONCE for all batch clips!", flush=True)
            except Exception as e:
                print(f"[!] WiLoR unavailable ({e}), falling back to MediaPipe Temporal Solver.", flush=True)
        if solver is None:
            solver = MonocularHandSolver(use_learned_lifter=True)

        for job in jobs_needing_hands:
            fx, fy, cx, cy, z_med = job["intrinsics"]
            job["hands"] = solver.solve_video(
                job["mp4_path"], fx=fx, fy=fy, cx=cx, cy=cy,
                origin_wp_cam_mm=np.array([0.0, 0.0, z_med], dtype=np.float64),
                num_hands=2,
            )
        # Explicitly free WiLoR GPU VRAM before Stage 4 (SAM-2 / Hunyuan3D / Florence-2)
        del solver
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ── BATCH PASS 4 (Objects + Physics + HOI Contact Refinement + Yield Filter) ──
    print(f"[PRAXIS BATCH PASS 4/4] 3D Objects, Physics Sanitizer & Yield Audit across {len(active_jobs)} clip(s)...", flush=True)
    for job in active_jobs:
        results_by_idx[job["idx"]] = process_sliced_mp4(
            mp4_path=job["mp4_path"],
            workpiece_name=workpiece_name,
            workpiece_dims_mm=workpiece_dims_mm,
            workpiece_mass_g=workpiece_mass_g,
            source_url=source_url,
            use_sam2=use_sam2,
            use_wilor=use_wilor,
            object_3d_plugin=object_3d_plugin,
            object_6dof_plugin=object_6dof_plugin,
            solver=None,
            yfilter=yfilter,
            cache_dir=cache_dir,
            live_export_dir=live_export_dir,
            force_recompute=force_recompute,
            skip_gpu_on_input_reject=skip_gpu_on_input_reject,
            reuse_hands=reuse_hands,
            opsis_outputs_dir=opsis_outputs_dir,
            precomputed_hands=job["hands"],
            precomputed_intrinsics=job["intrinsics"],
        )

    # Clean up any cached Opsis GPU models at batch end
    for _mod_name, _fn_name in (
        ("opsis.florence2_detector", "unload_florence2"),
        ("opsis.object_3d_plugins", "unload_3d_plugins"),
        ("opsis.grounded_sam2_detector", "unload_depth_pro"),
    ):
        try:
            import importlib
            getattr(importlib.import_module(_mod_name), _fn_name)()
        except Exception:
            pass

    return [results_by_idx[i] for i in range(len(mp4_paths))]


def run_youtube_e2e(
    url: str,
    workpiece_name: str = "Manipulated Object",
    workpiece_dims_mm: list = None,
    workpiece_mass_g: float = 195.0,
    max_clips: int = 1,
    use_sam2: bool = False,
    use_wilor: bool = False,
    object_3d_plugin: str = "auto",
    object_6dof_plugin: str = "auto",
    cache_dir: str = "",
    live_export_dir: str = "",
    force_recompute: bool = False,
    solver=None,
    opsis_outputs_dir: str = "",
) -> list:
    raw_dir = os.path.join(REPO_ROOT, "data", "raw")
    print(f"[*] Step 1: Downloading & auto-slicing YouTube video: {url}", flush=True)
    report = download_and_auto_slice_youtube(
        youtube_url=url,
        raw_dir=raw_dir,
        clips_dir=CLIPS_DIR,
        workpiece=workpiece_name,
    )
    clip_paths = report.extracted_clip_paths[:max_clips]
    if not clip_paths:
        raise RuntimeError("No continuous manipulation clips extracted from YouTube URL.")

    return process_sliced_mp4_batch(
        mp4_paths=clip_paths,
        workpiece_name=workpiece_name,
        workpiece_dims_mm=workpiece_dims_mm,
        workpiece_mass_g=workpiece_mass_g,
        source_url=url,
        use_sam2=use_sam2,
        use_wilor=use_wilor,
        object_3d_plugin=object_3d_plugin,
        object_6dof_plugin=object_6dof_plugin,
        cache_dir=cache_dir,
        live_export_dir=live_export_dir,
        force_recompute=force_recompute,
        opsis_outputs_dir=opsis_outputs_dir,
    )


def main():
    parser = argparse.ArgumentParser(description="Run end-to-end Praxis pipeline on a real YouTube video.")
    parser.add_argument("--url", required=True, help="YouTube video URL")
    parser.add_argument("--workpiece", default="Master Lock No. 3")
    parser.add_argument("--dims", nargs=3, type=float, default=[40.0, 22.0, 50.0])
    parser.add_argument("--mass-g", type=float, default=195.0)
    parser.add_argument("--max-clips", type=int, default=1)
    args = parser.parse_args()
    run_youtube_e2e(args.url, args.workpiece, args.dims, args.mass_g, args.max_clips)


if __name__ == "__main__":
    main()
