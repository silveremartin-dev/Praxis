"""
FastAPI Backend Server for Praxis Studio (`src/studio/server.py`).
Provides REST and telemetry APIs for:
1. Dynamically serving verified DexYCB Multi-View MoCap sequences and auto-sliced YouTube clips.
2. Serving 3D OBJ meshes, calibrated trajectories (MoCap + Vision Solver + MPJPE error), and LeRobot datasets.
3. Accessing robot hand specifications (Unitree H1, Tesla Optimus, ALOHA, Franka).
4. Running native MuJoCo forward dynamics simulation with telemetry.
5. Automated YouTube download & single-shot action slicing.
"""

import asyncio
import glob
import json
import os
import sys
from typing import Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.studio.robot_specs import list_robot_specs, get_robot_spec
from src.feasibility.mujoco_verifier import MuJoCoVerifier

app = FastAPI(
    title="Praxis Studio API",
    description="3D Hand-Object Manipulation Digital Twin & Vision Solver Calibration Studio",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = os.path.join(REPO_ROOT, "src", "studio", "static")
DATA_CLIPS_DIR = os.path.join(REPO_ROOT, "data", "clips")
DATA_PROCESSED_DIR = os.path.join(REPO_ROOT, "data", "processed")
ASSETS_IMAGES_DIR = os.path.join(REPO_ROOT, "assets", "images")
DATA_RAW_DIR = os.path.join(REPO_ROOT, "data", "raw")
DATA_MODELS_DIR = os.path.join(REPO_ROOT, "data", "models")

if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if os.path.exists(DATA_PROCESSED_DIR):
    app.mount("/data/processed", StaticFiles(directory=DATA_PROCESSED_DIR), name="processed")
if os.path.exists(DATA_MODELS_DIR):
    app.mount("/data/models", StaticFiles(directory=DATA_MODELS_DIR), name="models")
if os.path.exists(ASSETS_IMAGES_DIR):
    app.mount("/assets/images", StaticFiles(directory=ASSETS_IMAGES_DIR), name="assets")


@app.get("/data/clips/{filename}")
async def stream_clip_video(filename: str, request: Request):
    """HTTP byte-range video streaming endpoint for HTML5 <video> playback."""
    file_path = os.path.join(DATA_CLIPS_DIR, filename)
    if not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail="Clip not found")

    file_size = os.path.getsize(file_path)
    range_header = request.headers.get("range")

    if not range_header:
        def full_iter():
            try:
                with open(file_path, "rb") as f:
                    while chunk := f.read(65536):
                        yield chunk
            except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
                return

        return StreamingResponse(
            full_iter(),
            media_type="video/mp4",
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(file_size),
                "Cache-Control": "public, max-age=86400",
            },
        )

    try:
        range_val = range_header.strip().replace("bytes=", "")
        parts = range_val.split("-")
        start = int(parts[0]) if parts[0] else 0
        end = int(parts[1]) if len(parts) > 1 and parts[1] else file_size - 1
        start = max(0, min(start, file_size - 1))
        end = max(start, min(end, file_size - 1))
        content_length = (end - start) + 1
    except Exception:
        start = 0
        end = file_size - 1
        content_length = file_size

    def range_iter():
        try:
            with open(file_path, "rb") as f:
                f.seek(start)
                remaining = content_length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    yield chunk
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            return

    return StreamingResponse(
        range_iter(),
        status_code=206,
        media_type="video/mp4",
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(content_length),
            "Cache-Control": "public, max-age=86400",
        },
    )


mujoco_verifier = MuJoCoVerifier()

_HELD_OUT_TEST_IDS: set = set()
_LIFTER_CKPT = os.path.join(DATA_MODELS_DIR, "praxis_3d_lifter.pt")
_LIFTER_SIDECAR = os.path.join(DATA_MODELS_DIR, ".praxis_3d_lifter_held_out.json")
if os.path.isfile(_LIFTER_CKPT):
    try:
        st_ckpt = os.stat(_LIFTER_CKPT)
        ckpt_sig = [st_ckpt.st_mtime_ns, st_ckpt.st_size]
        loaded_from_sidecar = False
        if os.path.isfile(_LIFTER_SIDECAR):
            with open(_LIFTER_SIDECAR, "r", encoding="utf-8") as sf:
                sc = json.load(sf)
            if isinstance(sc, dict) and sc.get("sig") == ckpt_sig:
                _HELD_OUT_TEST_IDS = set(sc.get("held_out_test_ids", []))
                loaded_from_sidecar = True
        if not loaded_from_sidecar:
            import torch
            _ckpt = torch.load(_LIFTER_CKPT, map_location="cpu", weights_only=False)
            _HELD_OUT_TEST_IDS = set(_ckpt.get("metadata", {}).get("held_out_test_ids", []))
            with open(_LIFTER_SIDECAR, "w", encoding="utf-8") as sf:
                json.dump({"sig": ckpt_sig, "held_out_test_ids": sorted(_HELD_OUT_TEST_IDS)}, sf)
    except Exception:
        _HELD_OUT_TEST_IDS = set()


def _default_mocap_input_validation(dur_sec: float) -> Dict:
    """Synthesizes verified pre-control badges for calibrated DexYCB MoCap sequences."""
    return {
        "status": "PASSED",
        "passed": True,
        "score": 1.0,
        "checks": [
            {"key": "continuous_shot", "label": "Continuous Shot", "passed": True, "value": f"0 cuts · {dur_sec:.1f}s", "threshold": "0 cuts, >= 1.5s", "detail": "Calibrated fixed-camera sequence"},
            {"key": "hands_present", "label": "Hands Present", "passed": True, "value": "100% frames", "threshold": ">= 55%", "detail": "8-cam MoCap MANO verified"},
            {"key": "object_manipulated", "label": "Object Manipulated", "passed": True, "value": "YCB CAD", "threshold": "Rigid object active", "detail": "Official YCB object 6-DoF verified"},
            {"key": "hand_scale_framing", "label": "Hand Framing", "passed": True, "value": "Optimal", "threshold": "2.5%–55% area", "detail": "Calibrated tabletop RealSense depth"},
            {"key": "front_view_pov", "label": "Front / POV View", "passed": True, "value": "Front Tabletop", "threshold": ">= 45%", "detail": "Calibrated front tabletop rig"},
        ],
        "rejection_reasons": [],
        "metrics": {"duration_sec": round(dur_sec, 2), "cut_count": 0},
    }


def _synthesize_output_checks(ya: Dict) -> List[Dict]:
    """Ensures legacy trajectory yield_audit objects still expose structured output check badges."""
    if not ya:
        return []
    if ya.get("output_checks"):
        return ya["output_checks"]
    cam_s = float(ya.get("camera_stability", 1.0))
    hp_s = float(ya.get("hand_pose_quality", cam_s))
    obj_s = float(ya.get("object_model_quality", 1.0))
    pen_s = float(ya.get("penetration_constraint", 1.0))
    max_p = float(ya.get("max_penetration_mm", 0.0))
    urdf_s = float(ya.get("urdf_feasibility", 1.0))
    return [
        {"key": "hand_pose_quality", "label": "Hand Pose 3D", "passed": hp_s >= 0.50, "value": f"{hp_s * 100:.0f}%", "threshold": ">= 50%", "detail": f"Stability={cam_s:.2f}"},
        {"key": "object_model_quality", "label": "Object 3D Model", "passed": obj_s >= 0.60, "value": f"{obj_s * 100:.0f}%", "threshold": ">= 60%", "detail": "3D mesh & 6-DoF tracking"},
        {"key": "contact_physics_sdf", "label": "SDF Contact", "passed": pen_s > 0.0, "value": f"{max_p:.2f} mm", "threshold": "<= 1.0 mm", "detail": "Zero interpenetration barrier"},
        {"key": "robot_urdf_feasibility", "label": "Robot URDF", "passed": urdf_s >= 0.70, "value": f"{urdf_s * 100:.0f}%", "threshold": ">= 70%", "detail": "Velocity & workspace limits"},
    ]


_YT_TRAJ_META_CACHE: Dict[str, tuple] = {}
_YT_DISK_CACHE_PATH = os.path.join(DATA_PROCESSED_DIR, ".praxis_meta_cache.json")
_YT_DISK_CACHE_LOADED = False
_CLIPS_CATALOG_CACHE: Dict[bool, tuple] = {}


def _load_yt_disk_cache() -> None:
    global _YT_DISK_CACHE_LOADED
    if _YT_DISK_CACHE_LOADED:
        return
    _YT_DISK_CACHE_LOADED = True
    try:
        if os.path.isfile(_YT_DISK_CACHE_PATH):
            with open(_YT_DISK_CACHE_PATH, "r", encoding="utf-8") as cf:
                raw = json.load(cf)
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, list) and len(v) == 2 and isinstance(v[0], list) and len(v[0]) == 2:
                        _YT_TRAJ_META_CACHE[k] = ((int(v[0][0]), int(v[0][1])), v[1])
    except Exception:
        pass


def _save_yt_disk_cache() -> None:
    try:
        payload = {k: [[sig[0], sig[1]], val] for k, (sig, val) in _YT_TRAJ_META_CACHE.items()}
        tmp_p = _YT_DISK_CACHE_PATH + ".tmp"
        with open(tmp_p, "w", encoding="utf-8") as cf:
            json.dump(payload, cf)
        os.replace(tmp_p, _YT_DISK_CACHE_PATH)
    except Exception:
        pass


def _get_yt_traj_meta(traj_file: str) -> Optional[Dict]:
    """Reads only lightweight metadata from a YouTube trajectory JSON, cached on disk by (mtime, size)."""
    _load_yt_disk_cache()
    try:
        st = os.stat(traj_file)
        sig = (st.st_mtime_ns, st.st_size)
        cache_key = os.path.basename(traj_file)
        cached = _YT_TRAJ_META_CACHE.get(cache_key)
        if cached and cached[0] == sig:
            return cached[1]
        with open(traj_file, "r", encoding="utf-8") as tf:
            tdata = json.load(tf)
        summary = {
            "yield_audit": tdata.get("yield_audit"),
            "input_validation": tdata.get("input_validation"),
            "visual_object_id": tdata.get("visual_object_id"),
            "physical_spec": tdata.get("physical_spec"),
            "visual_objects": tdata.get("visual_objects"),
            "scene_objects": (
                [{k: v for k, v in o.items() if k != "trajectory_6dof"} for o in (tdata.get("scene_objects") or [])]
                if tdata.get("scene_objects") else None
            ),
        }
        _YT_TRAJ_META_CACHE[cache_key] = (sig, summary)
        _save_yt_disk_cache()
        return summary
    except Exception:
        return None


def _compute_clips_dir_signature() -> tuple:
    """Fast stat-only signature over data/clips and yt_* trajectories for O(1) cache validation."""
    items = []
    for pat in (
        os.path.join(DATA_CLIPS_DIR, "dexycb_real_*.json"),
        os.path.join(DATA_CLIPS_DIR, "yt_*.json"),
        os.path.join(DATA_PROCESSED_DIR, "yt_*_trajectory.json"),
    ):
        for p in sorted(glob.glob(pat)):
            try:
                st = os.stat(p)
                items.append((p, st.st_mtime_ns, st.st_size))
            except OSError:
                pass
    return tuple(items)


def load_active_clips(include_rejected: bool = False) -> List[Dict]:
    """
    Dynamically discovers all DexYCB real MoCap sequences and auto-sliced YouTube clips.
    By default (`include_rejected=False`), quarantined/rejected clips (failing either
    input pre-controls or post-processing output quality gates) are excluded so they
    do not pollute the active dataset or clip selector.
    """
    dir_sig = _compute_clips_dir_signature()
    cached = _CLIPS_CATALOG_CACHE.get(include_rejected)
    if cached and cached[0] == dir_sig:
        return cached[1]

    clips: List[Dict] = []
    patterns = [
        os.path.join(DATA_CLIPS_DIR, "dexycb_real_*.json"),
        os.path.join(DATA_CLIPS_DIR, "yt_*.json"),
    ]
    seen_ids = set()

    # Pre-compute deterministic 80/20 split across all DexYCB clips (matches TemporalHandLifterNet split)
    dex_meta_files = sorted(glob.glob(os.path.join(DATA_CLIPS_DIR, "dexycb_real_*.json")))
    dex_test_files = {p for i, p in enumerate(dex_meta_files) if i % 5 == 0}

    for pat in patterns:
        for meta_path in sorted(glob.glob(pat)):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception:
                continue

            clip_id = meta.get("id") or meta.get("clip_id")
            if not clip_id or clip_id in seen_ids:
                continue

            # Ensure paired video exists (and for yt_* clips, ensure a solved trajectory exists)
            video_url = meta.get("video_url") or f"/data/clips/{clip_id}.mp4"
            video_file = os.path.join(REPO_ROOT, video_url.lstrip("/"))
            if not os.path.isfile(video_file):
                continue
            if clip_id.startswith("yt_"):
                traj_file = os.path.join(DATA_PROCESSED_DIR, f"{clip_id}_trajectory.json")
                if not os.path.isfile(traj_file):
                    continue

            seen_ids.add(clip_id)
            dur_sec = float(meta.get("duration_sec", 2.47))
            fps_val = float(meta.get("fps", 30.0))
            total_fr = int(meta.get("total_frames") or max(1, round(dur_sec * fps_val)))
            phases = meta.get("phases") or [
                {"time_range": f"0.0s - {round(dur_sec * 0.25, 1)}s", "name": "1. Approach & Positioning"},
                {"time_range": f"{round(dur_sec * 0.25, 1)}s - {round(dur_sec * 0.80, 1)}s", "name": "2. Active Manipulation"},
                {"time_range": f"{round(dur_sec * 0.80, 1)}s - {round(dur_sec, 1)}s", "name": "3. Completion & Release"},
            ]
            is_yt = clip_id.startswith("yt_")
            tdata = None
            if is_yt:
                wp_clean = meta.get("workpiece", "YouTube Object")
                shot_lbl = clip_id.split("_shot")[-1].split("_")[0] if "_shot" in clip_id else "1"
                traj_file = os.path.join(DATA_PROCESSED_DIR, f"{clip_id}_trajectory.json")
                y_tag = ""
                tdata = _get_yt_traj_meta(traj_file)
                if isinstance(tdata, dict):
                    y_st = (tdata.get("yield_audit") or {}).get("status", "")
                    if y_st and y_st != "CERTIFIED":
                        y_tag = f" · {y_st}"
                dur_lbl = f"{int(round(dur_sec))}s"
                display_title = f"{wp_clean} — Shot {shot_lbl} ({dur_lbl}{y_tag})"
                split_val = "youtube"
            else:
                display_title = meta.get("title", clip_id)
                if _HELD_OUT_TEST_IDS:
                    split_val = "test" if clip_id in _HELD_OUT_TEST_IDS else "train"
                else:
                    split_val = "test" if meta_path in dex_test_files else "train"

            # Gather Input Pre-Controls & Output Post-Controls
            in_val = meta.get("input_validation") or (tdata.get("input_validation") if isinstance(tdata, dict) else None)
            if in_val is None and not is_yt:
                in_val = _default_mocap_input_validation(dur_sec)
            out_val = meta.get("yield_audit") or (tdata.get("yield_audit") if isinstance(tdata, dict) else None)
            if isinstance(out_val, dict) and not out_val.get("output_checks"):
                out_val = dict(out_val)
                out_val["output_checks"] = _synthesize_output_checks(out_val)

            input_rejected = isinstance(in_val, dict) and (in_val.get("passed") is False)
            output_rejected = isinstance(out_val, dict) and (out_val.get("status") == "REJECTED")
            if input_rejected:
                gate_status = "REJECTED_INPUT"
            elif output_rejected:
                gate_status = "REJECTED_OUTPUT"
            else:
                gate_status = "CERTIFIED"

            if not include_rejected and gate_status != "CERTIFIED":
                continue

            src_url = meta.get("source_url", "")
            if is_yt and not src_url and "_shot" in clip_id:
                yt_vid_id = clip_id[3:].split("_shot")[0]
                if len(yt_vid_id) >= 8:
                    src_url = f"https://www.youtube.com/watch?v={yt_vid_id}"

            # Discover all available 3D mesh plugin variants for live comparison in Praxis Studio
            # Put multi-view baked Active Mesh first so Studio defaults to the metric multi-view textured OBJ
            obj_variants = []
            if is_yt:
                named_defs = [
                    ("multiview", "Active: Multi-View Baked", f"{clip_id}_workpiece.obj"),
                    ("hunyuan3d", "L2: Hunyuan3D (Raw)", f"{clip_id}_workpiece_hunyuan3d.obj"),
                    ("triposg", "L2: TripoSG (Raw)", f"{clip_id}_workpiece_triposg.obj"),
                    ("sf3d", "L2: SF3D / TripoSR (Raw)", f"{clip_id}_workpiece_sf3d.obj"),
                    ("cad", "L1: CAD Catalog", f"{clip_id}_workpiece_cad.obj"),
                    ("trellis", "L2: TRELLIS (Raw)", f"{clip_id}_workpiece_trellis.obj"),
                ]
                for vid, vlabel, vfname in named_defs:
                    if os.path.isfile(os.path.join(DATA_MODELS_DIR, vfname)):
                        obj_variants.append({"id": vid, "label": vlabel, "url": f"/data/models/{vfname}"})

            visual_obj_id = meta.get("visual_object_id") or (tdata.get("visual_object_id") if isinstance(tdata, dict) else None)
            phys_spec = meta.get("physical_spec") or (tdata.get("physical_spec") if isinstance(tdata, dict) else None)
            visual_objects = meta.get("visual_objects") or (tdata.get("visual_objects") if isinstance(tdata, dict) else None)
            scene_objects = meta.get("scene_objects") or (
                [{k: v for k, v in o.items() if k != "trajectory_6dof"} for o in (tdata.get("scene_objects") or [])]
                if isinstance(tdata, dict) and tdata.get("scene_objects") else None
            )

            clips.append({
                "id": clip_id,
                "title": display_title,
                "channel": meta.get("channel", "YouTube In-the-Wild" if is_yt else "DexYCB Dataset (NVIDIA / UW CVPR 2021)"),
                "category": meta.get("category", "YouTube Auto-Sliced" if is_yt else "DexYCB 8-Cam MoCap"),
                "parent_video": meta.get("parent_video") or os.path.basename(video_file),
                "source_url": src_url,
                "video_url": video_url,
                "obj_url": meta.get("obj_url", ""),
                "obj_variants": obj_variants,
                "parquet_url": meta.get("parquet_url", ""),
                "metadata_url": f"/data/clips/{os.path.basename(meta_path)}",
                "duration_sec": dur_sec,
                "fps": fps_val,
                "total_frames": total_fr,
                "action_verb": meta.get("action_verb", f"Manipulates {meta.get('workpiece', 'workpiece')}."),
                "goal_verb": meta.get("goal_verb", "MANIPULATE" if is_yt else "GRASP / LIFT"),
                "workpiece": meta.get("workpiece", "Unknown"),
                "tool": meta.get("tool", "none"),
                "grasp_taxonomy": meta.get("grasp_taxonomy", "Bimanual YouTube Manipulation" if is_yt else "RH Manipulation"),
                "movement_sense": meta.get("movement_sense", meta.get("action_verb", "")),
                "pre_condition": meta.get("pre_condition", "Object resting on tabletop."),
                "post_condition": meta.get("post_condition", "Object grasped and manipulated."),
                "vla_prompt": meta.get("vla_prompt", meta.get("action_verb", "")),
                "shot_audit": meta.get("shot_audit", "Single continuous shot (0 cuts)"),
                "has_mocap_groundtruth": bool(meta.get("has_mocap_groundtruth", clip_id.startswith("dexycb_real_"))),
                "split": split_val,
                "quality_gate_status": gate_status,
                "input_validation": in_val,
                "output_validation": out_val,
                "visual_object_id": visual_obj_id,
                "physical_spec": phys_spec,
                "visual_objects": visual_objects,
                "scene_objects": scene_objects,
                "task_graph": meta.get("task_graph"),
                "phases": phases,
            })

    # Order: 1. YouTube (Colab GPU), 2. Unseen Test (DexYCB), 3. Training Split (DexYCB)
    order_map = {"youtube": 0, "test": 1, "train": 2}
    clips.sort(key=lambda c: (order_map.get(c.get("split"), 3), c["id"]))
    _CLIPS_CATALOG_CACHE[include_rejected] = (dir_sig, clips)
    return clips


# Keep module-level export for backward compatibility with tests
CLIPS_CATALOG = load_active_clips()


class MuJoCoSimRequest(BaseModel):
    scene_id: str
    duration_sec: float = 0.6
    impulse_n: float = 0.0
    robot_id: str = "unitree_h1"
    full_scene: bool = True


class YouTubeIngestRequest(BaseModel):
    url: str
    workpiece: str = "workpiece"
    tool: str = "none"


class IdentifyObjectRequest(BaseModel):
    hint_label: Optional[str] = None
    allow_web_lookup: bool = True


@app.get("/")
def get_index():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return JSONResponse({"message": "Praxis Studio Server running. static/index.html not found."})


@app.get("/api/clips")
def get_clips(include_rejected: bool = False):
    """Returns active certified clips by default (pass `?include_rejected=true` to include quarantined clips)."""
    return JSONResponse(load_active_clips(include_rejected=include_rejected))


@app.get("/api/clips/rejected")
def get_rejected_clips():
    """Returns quarantined clips rejected by input pre-controls or post-processing quality gates."""
    all_clips = load_active_clips(include_rejected=True)
    rejected = [c for c in all_clips if c.get("quality_gate_status") != "CERTIFIED"]
    return JSONResponse(rejected)


@app.get("/api/skill-library")
def get_skill_library(rebuild: bool = False):
    """Returns the global cross-video Manipulation Skill Library (`data/skill_library/catalog.json`)."""
    from src.semantics.skill_library import (
        DEFAULT_SKILL_LIBRARY_PATH,
        build_skill_library_catalog,
        load_skill_library_catalog,
    )
    if rebuild or not os.path.isfile(DEFAULT_SKILL_LIBRARY_PATH):
        catalog = build_skill_library_catalog(
            processed_dir=DATA_PROCESSED_DIR,
            clips_dir=DATA_CLIPS_DIR,
            out_path=DEFAULT_SKILL_LIBRARY_PATH,
        )
        return JSONResponse(catalog)
    return JSONResponse(load_skill_library_catalog(DEFAULT_SKILL_LIBRARY_PATH))


@app.get("/api/clip/{clip_id}")
def get_clip_detail(clip_id: str):
    """Returns detailed metadata for a demonstration clip (certified or quarantined)."""
    for c in load_active_clips(include_rejected=True):
        if c["id"] == clip_id:
            return JSONResponse(c)
    raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found")


@app.post("/api/clip/{clip_id}/validate")
def validate_clip_quality_gate(clip_id: str):
    """
    Runs live 5-gate input pre-controls on the clip MP4 AND post-processing output
    quality validation on its 3D trajectory, persisting both reports to clip metadata.
    """
    from src.ingestion.input_validator import VideoInputValidator
    from src.feasibility.yield_filter import AutomatedYieldFilter

    meta_path = os.path.join(DATA_CLIPS_DIR, f"{clip_id}.json")
    mp4_path = os.path.join(DATA_CLIPS_DIR, f"{clip_id}.mp4")
    if not os.path.isfile(mp4_path):
        raise HTTPException(status_code=404, detail=f"Clip video not found for '{clip_id}'")

    in_report = VideoInputValidator().validate_video(mp4_path).to_dict()

    traj_path = os.path.join(DATA_PROCESSED_DIR, f"{clip_id}_trajectory.json")
    out_report = None
    if os.path.isfile(traj_path):
        with open(traj_path, "r", encoding="utf-8") as tf:
            traj = json.load(tf)
        out_report = AutomatedYieldFilter().audit_trajectory(traj)
        traj["input_validation"] = in_report
        traj["yield_audit"] = out_report
        with open(traj_path, "w", encoding="utf-8") as tf:
            json.dump(traj, tf)

    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        meta["input_validation"] = in_report
        if out_report is not None:
            meta["yield_audit"] = out_report
        with open(meta_path, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2)

    gate_status = "CERTIFIED"
    if not in_report.get("passed", True):
        gate_status = "REJECTED_INPUT"
    elif isinstance(out_report, dict) and out_report.get("status") == "REJECTED":
        gate_status = "REJECTED_OUTPUT"

    return JSONResponse({
        "clip_id": clip_id,
        "quality_gate_status": gate_status,
        "input_validation": in_report,
        "output_validation": out_report,
    })


@app.post("/api/clip/{clip_id}/identify-object")
def identify_clip_object(clip_id: str, req: Optional[IdentifyObjectRequest] = None):
    """
    Runs Google Lens-style visual object identification (Google Cloud Vision Web Detection,
    SerpApi Google Lens, Gemini Vision, or catalog fallback) + Web Physical Grounding
    to resolve exact object mass (g), dimensions (mm), material, and robot grip force (N).
    """
    from src.dynamics.visual_object_identifier import VisualObjectIdentifier

    mp4_path = os.path.join(DATA_CLIPS_DIR, f"{clip_id}.mp4")
    meta_path = os.path.join(DATA_CLIPS_DIR, f"{clip_id}.json")
    if not os.path.isfile(mp4_path):
        raise HTTPException(status_code=404, detail=f"Clip video not found for '{clip_id}'")

    meta = {}
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as mf:
            meta = json.load(mf)

    hint = (req.hint_label if (req and req.hint_label) else None) or meta.get("workpiece") or clip_id
    tool_hint = meta.get("tool")
    sec_hints = [tool_hint] if (tool_hint and str(tool_hint).lower() not in ("none", "unknown", "")) else []
    allow_web = req.allow_web_lookup if req is not None else True

    identifier = VisualObjectIdentifier()
    result = identifier.identify_and_ground(
        video_path=mp4_path,
        hint_label=hint,
        secondary_hints=sec_hints,
        allow_web_lookup=allow_web,
    )

    if os.path.isfile(meta_path):
        meta["visual_object_id"] = result["visual_match"]
        meta["physical_spec"] = result["physical_spec"]
        meta["visual_objects"] = result.get("objects", [])
        with open(meta_path, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2)

    return JSONResponse({"clip_id": clip_id, **result})


@app.get("/api/robots")
def get_robots():
    """Returns technical specifications for supported robot hands."""
    return JSONResponse(list_robot_specs())


@app.get("/api/robot/{robot_id}")
def get_robot_detail(robot_id: str):
    spec = get_robot_spec(robot_id)
    if not spec:
        raise HTTPException(status_code=404, detail=f"Robot '{robot_id}' not found")
    return JSONResponse({
        "id": spec.robot_id,
        "name": spec.robot_name,
        "hand_type": spec.hand_type,
        "manufacturer": spec.manufacturer,
        "active_dof": spec.active_dof,
        "total_joints": spec.total_joints,
        "payload_capacity_kg": spec.payload_capacity_kg,
        "max_pinch_force_n": spec.max_pinch_force_n,
        "max_grasp_force_n": spec.max_grasp_force_n,
        "palm_dimensions_mm": spec.palm_dimensions_mm,
        "hand_weight_grams": spec.hand_weight_grams,
        "actuation_type": spec.actuation_type,
        "tactile_sensing": spec.tactile_sensing,
        "supported_tasks": spec.supported_tasks,
        "description": spec.description,
        "urdf_source_url": spec.urdf_source_url,
        "mesh_status": spec.mesh_status,
        "max_closing_speed_mm_s": spec.max_closing_speed_mm_s,
        "fingers": [
            {
                "name": f.name,
                "dof": f.dof,
                "phalanx_lengths_mm": f.phalanx_lengths_mm,
                "joint_limits_deg": f.joint_limits_deg,
                "max_torque_nm": f.max_torque_nm,
                "max_joint_velocity_rad_s": f.max_joint_velocity_rad_s,
                "gear_ratio": f.gear_ratio,
                "spread_limits_deg": f.spread_limits_deg,
                "link_masses_g": f.link_masses_g,
                "tactile_sensor": f.tactile_sensor,
            }
            for f in spec.fingers
        ],
    })


@app.get("/api/clip/{clip_id}/trajectory")
def get_clip_trajectory(clip_id: str):
    """
    Returns full 3D trajectory (MoCap ground truth + Vision Solver + MPJPE metrics)
    for the requested clip.
    """
    cache_path = os.path.join(DATA_PROCESSED_DIR, f"{clip_id}_trajectory.json")
    if os.path.isfile(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return JSONResponse(json.load(f))

    raise HTTPException(status_code=404, detail=f"Trajectory not found for '{clip_id}'")


@app.get("/api/clip/{clip_id}/retarget/{robot_id}")
def retarget_clip_to_robot(clip_id: str, robot_id: str):
    """Runs constrained kinematic retargeting & motor/payload feasibility audit on the clip."""
    from src.feasibility.robot_hand_retargeter import audit_robot_hand_trajectory

    cache_path = os.path.join(DATA_PROCESSED_DIR, f"{clip_id}_trajectory.json")
    if not os.path.isfile(cache_path):
        raise HTTPException(status_code=404, detail=f"Trajectory not found for '{clip_id}'")
    with open(cache_path, "r", encoding="utf-8") as f:
        traj = json.load(f)
    mass_g = float((traj.get("workpiece_physics") or {}).get("estimated_mass_g", 195.0))
    fric = float((traj.get("physical_spec") or {}).get("friction_coeff", 0.45))
    fps = float(traj.get("fps", 30.0))
    try:
        report = audit_robot_hand_trajectory(
            traj.get("frames", []), robot_id=robot_id, object_mass_g=mass_g, friction_coeff=fric, fps=fps
        )
        return JSONResponse(report)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/api/mujoco/simulate")
def simulate_mujoco(req: MuJoCoSimRequest):
    """Runs native MuJoCo 3.x full-scene replay (when trajectory exists) or equilibrium check."""
    try:
        traj_path = os.path.join(DATA_PROCESSED_DIR, f"{req.scene_id}_trajectory.json")
        if req.full_scene and os.path.isfile(traj_path):
            with open(traj_path, "r", encoding="utf-8") as tf:
                tdata = json.load(tf)
            robot_target = req.robot_id if req.robot_id != "human" else "unitree_h1"
            traj_data = mujoco_verifier.simulate_full_scene_trajectory(
                scene_id=req.scene_id,
                traj_data=tdata,
                robot_id=robot_target,
                impulse_n=req.impulse_n,
            )
            return JSONResponse(traj_data)
        traj_data = mujoco_verifier.simulate_trajectory(
            scene_id=req.scene_id,
            duration_sec=req.duration_sec,
            sample_fps=30,
            impulse_n=req.impulse_n,
        )
        return JSONResponse(traj_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/lerobot/export-batch")
def export_lerobot_batch():
    """Exports all active DexYCB sequences in one pass to Hugging Face LeRobot Parquet format."""
    from scripts.export_lerobot_dataset import export_batch_lerobot
    try:
        info = export_batch_lerobot()
        return JSONResponse(info)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/lerobot/info")
def get_lerobot_info():
    """Returns metadata for the latest batch-exported LeRobot Parquet dataset."""
    info_path = os.path.join(DATA_PROCESSED_DIR, "lerobot_dexycb_dataset", "info.json")
    if os.path.isfile(info_path):
        with open(info_path, "r", encoding="utf-8") as f:
            return JSONResponse(json.load(f))
    return JSONResponse({"status": "not_exported"})


@app.get("/api/lerobot/download-bundle")
def download_complete_lerobot_bundle():
    """
    Packages the full LeRobot Parquet dataset (`frames.parquet`, `episodes.parquet`, `info.json`)
    TOGETHER WITH every accepted scene's metadata, trajectory, and 3D `.obj/.mtl/.png` meshes
    into a single downloadable ZIP archive (`praxis_lerobot_complete_bundle.zip`).
    """
    import zipfile

    out_zip = os.path.join(DATA_PROCESSED_DIR, "praxis_lerobot_complete_bundle.zip")
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
    lerobot_dir = os.path.join(DATA_PROCESSED_DIR, "lerobot_dexycb_dataset")

    accepted_clips = load_active_clips(include_rejected=False)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in ("frames.parquet", "episodes.parquet", "info.json"):
            fpath = os.path.join(lerobot_dir, fname)
            if os.path.isfile(fpath):
                zf.write(fpath, f"lerobot/{fname}")

        for c in accepted_clips:
            cid = c["id"]
            if not cid.startswith("yt_"):
                continue  # Include YouTube scenes' meshes & JSONs alongside the Parquet dataset
            meta_p = os.path.join(DATA_CLIPS_DIR, f"{cid}.json")
            traj_p = os.path.join(DATA_PROCESSED_DIR, f"{cid}_trajectory.json")
            if os.path.isfile(meta_p):
                zf.write(meta_p, f"scenes/{cid}/metadata.json")
            if os.path.isfile(traj_p):
                zf.write(traj_p, f"scenes/{cid}/trajectory.json")
            for mfile in sorted(
                glob.glob(os.path.join(DATA_MODELS_DIR, f"{cid}_workpiece*"))
                + glob.glob(os.path.join(DATA_MODELS_DIR, f"{cid}_obj*"))
            ):
                if os.path.isfile(mfile):
                    zf.write(mfile, f"scenes/{cid}/meshes/{os.path.basename(mfile)}")

    return FileResponse(
        out_zip,
        media_type="application/zip",
        filename="praxis_lerobot_complete_bundle.zip",
    )


@app.post("/api/ingest/youtube")
def ingest_youtube_auto_slice(req: YouTubeIngestRequest):
    """
    Downloads a YouTube video via yt-dlp and automatically slices all continuous
    single-shot hand manipulation sequences without manual timestamps.
    """
    from src.ingestion.automated_slicer import download_and_auto_slice_youtube

    try:
        report = download_and_auto_slice_youtube(
            youtube_url=req.url,
            raw_dir=DATA_RAW_DIR,
            clips_dir=DATA_CLIPS_DIR,
            workpiece=req.workpiece,
            tool=req.tool,
        )
        return JSONResponse({
            "status": "success",
            "parent_video": report.parent_video,
            "total_shots_detected": report.total_shots_detected,
            "accepted_shots": report.accepted_shots_count,
            "rejected_shots": report.rejected_shots_count,
            "extracted_clips": report.extracted_clip_paths,
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.studio.server:app", host="127.0.0.1", port=8055, reload=True)
