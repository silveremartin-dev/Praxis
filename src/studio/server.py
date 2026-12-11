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
if os.path.isfile(_LIFTER_CKPT):
    try:
        import torch
        _ckpt = torch.load(_LIFTER_CKPT, map_location="cpu", weights_only=False)
        _HELD_OUT_TEST_IDS = set(_ckpt.get("metadata", {}).get("held_out_test_ids", []))
    except Exception:
        _HELD_OUT_TEST_IDS = set()


def load_active_clips() -> List[Dict]:
    """
    Dynamically discovers all active DexYCB real MoCap sequences and auto-sliced YouTube clips.
    Scales cleanly from 3 to 300+ sequences with zero hardcoded catalog entries.
    """
    clips: List[Dict] = []
    patterns = [
        os.path.join(DATA_CLIPS_DIR, "dexycb_real_*.json"),
        os.path.join(DATA_CLIPS_DIR, "yt_*.json"),
    ]
    seen_ids = set()

    # Pre-compute deterministic 80/20 split across all DexYCB clips (matches TemporalHandLifterNet split)
    dex_meta_files = sorted(glob.glob(os.path.join(DATA_CLIPS_DIR, "dexycb_real_*.json")))
    dex_test_files = {p for i, p in enumerate(dex_meta_files) if i % 5 == 0}

    # Determine the newest YouTube trajectory's pipeline_fingerprint so any older/stale clip is clearly flagged
    latest_yt_fp = ""
    latest_yt_mtime = -1.0
    for _tp in glob.glob(os.path.join(DATA_PROCESSED_DIR, "yt_*_trajectory.json")):
        try:
            _mt = os.path.getmtime(_tp)
            if _mt > latest_yt_mtime:
                with open(_tp, "r", encoding="utf-8") as _f:
                    _fp = json.load(_f).get("pipeline_fingerprint", "")
                if _fp:
                    latest_yt_mtime = _mt
                    latest_yt_fp = _fp
        except Exception:
            pass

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
            if is_yt:
                wp_clean = meta.get("workpiece", "YouTube Object")
                shot_lbl = clip_id.split("_shot")[-1].split("_")[0] if "_shot" in clip_id else "1"
                # Read yield status & trajectory update timestamp so user immediately sees what was updated
                traj_file = os.path.join(DATA_PROCESSED_DIR, f"{clip_id}_trajectory.json")
                y_tag = ""
                upd_tag = ""
                try:
                    import datetime as _dt
                    mtime = os.path.getmtime(traj_file)
                    upd_tag = _dt.datetime.fromtimestamp(mtime).strftime("%d/%m %H:%M")
                    with open(traj_file, "r", encoding="utf-8") as tf:
                        tdata = json.load(tf)
                    y_st = (tdata.get("yield_audit") or {}).get("status", "")
                    if y_st:
                        y_tag = f" · {y_st}"
                    clip_fp = tdata.get("pipeline_fingerprint", "")
                    if latest_yt_fp and clip_fp != latest_yt_fp:
                        y_tag += " · OUTDATED"
                except Exception:
                    pass
                dur_lbl = f"{int(round(dur_sec))}s"
                display_title = f"{wp_clean} — Shot {shot_lbl} ({dur_lbl}{y_tag}" + (f" · {upd_tag})" if upd_tag else ")")
                split_val = "youtube"
            else:
                display_title = meta.get("title", clip_id)
                if _HELD_OUT_TEST_IDS:
                    split_val = "test" if clip_id in _HELD_OUT_TEST_IDS else "train"
                else:
                    split_val = "test" if meta_path in dex_test_files else "train"

            src_url = meta.get("source_url", "")
            if is_yt and not src_url and "_shot" in clip_id:
                yt_vid_id = clip_id[3:].split("_shot")[0]
                if len(yt_vid_id) >= 8:
                    src_url = f"https://www.youtube.com/watch?v={yt_vid_id}"

            # Discover all available 3D mesh plugin variants for live comparison in Praxis Studio
            obj_variants = []
            if is_yt:
                var_defs = [
                    ("default", "Active Mesh", f"{clip_id}_workpiece.obj"),
                    ("cad", "L1: CAD Catalog", f"{clip_id}_workpiece_cad.obj"),
                    ("hunyuan3d", "L2: Hunyuan3D", f"{clip_id}_workpiece_hunyuan3d.obj"),
                    ("triposg", "L2: TripoSG", f"{clip_id}_workpiece_triposg.obj"),
                    ("sf3d", "L2: SF3D / TripoSR", f"{clip_id}_workpiece_sf3d.obj"),
                    ("trellis", "L2: TRELLIS", f"{clip_id}_workpiece_trellis.obj"),
                ]
                for vid, vlabel, vfname in var_defs:
                    if os.path.isfile(os.path.join(DATA_MODELS_DIR, vfname)):
                        obj_variants.append({"id": vid, "label": vlabel, "url": f"/data/models/{vfname}"})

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
                "phases": phases,
            })

    # Order: 1. YouTube (Colab GPU), 2. Unseen Test (DexYCB), 3. Training Split (DexYCB)
    order_map = {"youtube": 0, "test": 1, "train": 2}
    clips.sort(key=lambda c: (order_map.get(c.get("split"), 3), c["id"]))
    return clips


# Keep module-level export for backward compatibility with tests
CLIPS_CATALOG = load_active_clips()


class MuJoCoSimRequest(BaseModel):
    scene_id: str
    duration_sec: float = 0.6
    impulse_n: float = 0.0


class YouTubeIngestRequest(BaseModel):
    url: str
    workpiece: str = "workpiece"
    tool: str = "none"


@app.get("/")
def get_index():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return JSONResponse({"message": "Praxis Studio Server running. static/index.html not found."})


@app.get("/api/clips")
def get_clips():
    """Returns all active DexYCB real sequences and auto-sliced YouTube clips."""
    return JSONResponse(load_active_clips())


@app.get("/api/clip/{clip_id}")
def get_clip_detail(clip_id: str):
    """Returns detailed metadata for a demonstration clip."""
    for c in load_active_clips():
        if c["id"] == clip_id:
            return JSONResponse(c)
    raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found")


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
        "fingers": [
            {
                "name": f.name,
                "dof": f.dof,
                "phalanx_lengths_mm": f.phalanx_lengths_mm,
                "joint_limits_deg": f.joint_limits_deg,
                "max_torque_nm": f.max_torque_nm,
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


@app.post("/api/mujoco/simulate")
def simulate_mujoco(req: MuJoCoSimRequest):
    """Runs native MuJoCo forward dynamics stepping on the selected scene."""
    try:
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
