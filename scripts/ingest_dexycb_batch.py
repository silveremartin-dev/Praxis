"""
Scalable Batch DexYCB Ingestion Pipeline (`scripts/ingest_dexycb_batch.py`).

Streams authentic multi-view MoCap sequences directly from the official DexYCB archives,
extracts official centered YCB CAD models (`textured_simple.obj`), encodes browser-compatible
H.264 MP4 clips (yuv420p, 30 fps), and exports calibrated 3D trajectories + metadata JSONs.

Praxis Studio dynamically discovers every ingested sequence under `data/clips/dexycb_real_*.json`,
scaling cleanly from 3 to 300+ sequences with zero manual registration.

Usage:
    python scripts/ingest_dexycb_batch.py --max-sequences 10
    python scripts/ingest_dexycb_batch.py --max-sequences 300 --subjects 20200709-subject-01 20200813-subject-02
"""

import argparse
import glob
import json
import os
import re
import tarfile
import urllib.request
from typing import Dict, List

import cv2
import imageio
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_ROOT = os.path.join(REPO_ROOT, "data", "benchmarks", "raw")
CLIPS_DIR = os.path.join(REPO_ROOT, "data", "clips")
PROCESSED_DIR = os.path.join(REPO_ROOT, "data", "processed")
MODELS_DIR = os.path.join(REPO_ROOT, "data", "models", "ycb")

TARGET_CAM = "932122060861"
FX, FY = 615.197998, 615.421997
CX, CY = 319.467987, 243.682999
IMG_W, IMG_H = 640, 480
M_CV2GL = np.diag([1.0, -1.0, -1.0])

# Official DexYCB Subject Google Drive Archive IDs (100 sequences per subject -> 300 total here)
SUBJECT_ARCHIVES: Dict[str, str] = {
    "20200709-subject-01": "1Ehh92wDE3CWAiKG7E9E73HjN2Xk2XfEk",
    "20200813-subject-02": "1Uo7MLqTbXEa-8s7YQZ3duugJ1nXFEo62",
    "20200820-subject-03": "1FkUxas8sv8UcVGgAzmSZlJw1eI5W5CXq",
}

YCB_CLASSES: Dict[int, Dict] = {
    1:  {"id": "002_master_chef_can",  "name": "YCB 002 Master Chef Can",  "dims": [102.0, 102.0, 139.0], "mass_g": 414.0},
    2:  {"id": "003_cracker_box",      "name": "YCB 003 Cracker Box",      "dims": [213.0, 158.0, 60.0],  "mass_g": 411.0},
    3:  {"id": "004_sugar_box",        "name": "YCB 004 Sugar Box",        "dims": [175.0, 89.0, 38.0],   "mass_g": 514.0},
    4:  {"id": "005_tomato_soup_can",  "name": "YCB 005 Tomato Soup Can",  "dims": [67.0, 67.0, 101.0],   "mass_g": 349.0},
    5:  {"id": "006_mustard_bottle",   "name": "YCB 006 Mustard Bottle",   "dims": [98.0, 67.0, 192.0],   "mass_g": 603.0},
    6:  {"id": "007_tuna_fish_can",    "name": "YCB 007 Tuna Fish Can",    "dims": [85.0, 85.0, 33.0],    "mass_g": 171.0},
    7:  {"id": "008_pudding_box",      "name": "YCB 008 Pudding Box",      "dims": [110.0, 89.0, 35.0],   "mass_g": 187.0},
    8:  {"id": "009_gelatin_box",      "name": "YCB 009 Gelatin Box",      "dims": [85.0, 73.0, 28.0],    "mass_g": 97.0},
    9:  {"id": "010_potted_meat_can",  "name": "YCB 010 Potted Meat Can",  "dims": [102.1, 60.3, 83.6],   "mass_g": 370.0},
    10: {"id": "011_banana",           "name": "YCB 011 Banana",           "dims": [190.0, 38.0, 36.0],   "mass_g": 66.0},
    11: {"id": "019_pitcher_base",     "name": "YCB 019 Pitcher Base",     "dims": [145.0, 108.0, 238.0], "mass_g": 178.0},
    12: {"id": "021_bleach_cleanser",  "name": "YCB 021 Bleach Cleanser",  "dims": [102.4, 67.8, 250.6],  "mass_g": 602.0},
    13: {"id": "024_bowl",             "name": "YCB 024 Bowl",             "dims": [161.4, 161.1, 55.0],  "mass_g": 147.0},
    14: {"id": "025_mug",              "name": "YCB 025 Mug",              "dims": [117.0, 80.0, 82.0],   "mass_g": 118.0},
    15: {"id": "035_power_drill",      "name": "YCB 035 Power Drill",      "dims": [184.0, 187.0, 52.0],  "mass_g": 895.0},
    16: {"id": "036_wood_block",       "name": "YCB 036 Wood Block",       "dims": [85.0, 85.0, 200.0],   "mass_g": 729.0},
    17: {"id": "037_scissors",         "name": "YCB 037 Scissors",         "dims": [200.0, 95.0, 15.0],   "mass_g": 82.0},
    18: {"id": "040_large_marker",     "name": "YCB 040 Large Marker",     "dims": [121.0, 19.0, 19.0],   "mass_g": 15.8},
    19: {"id": "051_large_clamp",      "name": "YCB 051 Large Clamp",      "dims": [202.0, 140.0, 35.0],  "mass_g": 125.0},
    20: {"id": "052_extra_large_clamp","name": "YCB 052 Extra Large Clamp","dims": [215.0, 165.0, 38.0],  "mass_g": 202.0},
    21: {"id": "061_foam_brick",       "name": "YCB 061 Foam Brick",       "dims": [75.0, 50.0, 50.0],    "mass_g": 28.0},
}


def project_to_norm_2d(pts_cam_m: np.ndarray) -> List[List[float]]:
    x = pts_cam_m[:, 0]
    y = pts_cam_m[:, 1]
    z = np.clip(pts_cam_m[:, 2], 1e-4, None)
    u = FX * (x / z) + CX
    v = FY * (y / z) + CY
    return np.column_stack([u / IMG_W, v / IMG_H]).tolist()


def preextract_all_ycb_cad_models() -> None:
    """Extracts all 21 official centered DexYCB `textured_simple.obj` models in a single pass."""
    missing = [
        info["id"]
        for info in YCB_CLASSES.values()
        if not os.path.isfile(os.path.join(MODELS_DIR, "models", info["id"], "textured_simple.obj"))
    ]
    if not missing:
        return
    hf_cache = os.path.expanduser("~/.cache/huggingface/hub")
    tar_paths = glob.glob(os.path.join(hf_cache, "**/models.tar.gz"), recursive=True)
    if not tar_paths:
        print("[!] models.tar.gz not found in HuggingFace cache; CAD models may be missing.")
        return
    print(f"[*] Pre-extracting {len(missing)} official YCB CAD models from models.tar.gz...", flush=True)
    missing_set = set(missing)
    with tarfile.open(tar_paths[0], "r:gz") as tar:
        for m in tar.getmembers():
            if m.name.endswith("textured_simple.obj"):
                parts = m.name.split("/")
                if len(parts) >= 2 and parts[1] in missing_set:
                    tar.extract(m, path=MODELS_DIR)
    print("    [OK] All YCB CAD models ready.", flush=True)


def ensure_ycb_cad_model(ycb_folder_id: str) -> str:
    """Returns URL path to the official centered DexYCB `textured_simple.obj`."""
    return f"/data/models/ycb/models/{ycb_folder_id}/textured_simple.obj"


def compile_sequence(raw_dir: str, seq_code: str, subject_name: str) -> bool:
    """Compiles a raw DexYCB sequence directory into H.264 MP4 + calibrated trajectory + metadata."""
    meta_path = os.path.join(raw_dir, "meta.yml")
    if not os.path.isfile(meta_path):
        return False
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = yaml.safe_load(f)

    img_files = sorted(glob.glob(os.path.join(raw_dir, "color_*.jpg")))
    label_files = sorted(glob.glob(os.path.join(raw_dir, "labels_*.npz")))
    n_frames = min(len(img_files), len(label_files))
    if n_frames < 30:
        return False

    ycb_ids = meta.get("ycb_ids", [13])
    grasp_ind = int(meta.get("ycb_grasp_ind", 0))
    ycb_class_id = ycb_ids[grasp_ind] if grasp_ind < len(ycb_ids) else ycb_ids[0]
    ycb_info = YCB_CLASSES.get(ycb_class_id, YCB_CLASSES[13])

    clip_id = f"dexycb_real_{seq_code}"
    out_mp4 = os.path.join(CLIPS_DIR, f"{clip_id}.mp4")
    out_traj = os.path.join(PROCESSED_DIR, f"{clip_id}_trajectory.json")
    out_meta = os.path.join(CLIPS_DIR, f"{clip_id}.json")

    obj_url = ensure_ycb_cad_model(ycb_info["id"])

    # 1. Encode H.264 MP4 (browser-compatible yuv420p)
    if not os.path.isfile(out_mp4):
        writer = imageio.get_writer(out_mp4, fps=30.0, codec="libx264", quality=8, pixelformat="yuv420p")
        for img_p in img_files[:n_frames]:
            bgr = cv2.imread(img_p)
            writer.append_data(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        writer.close()

    # 2. Compute calibrated 1:1 Three.js world frame anchored on initial workpiece centroid
    d0 = np.load(label_files[0])
    pose_y_0 = d0["pose_y"]
    origin_wp = (pose_y_0[grasp_ind][:3, 3] if len(pose_y_0.shape) == 3 else pose_y_0[:3, 3]) * 1000.0
    cam_pos_three = [round(float(c), 2) for c in (M_CV2GL @ (-origin_wp))]
    cam_dist_mm = round(float(np.linalg.norm(origin_wp)), 1)

    w, d_dim, h = ycb_info["dims"]
    local_corners = np.array([
        [-w/2, -d_dim/2, -h/2], [ w/2, -d_dim/2, -h/2], [ w/2,  d_dim/2, -h/2], [-w/2,  d_dim/2, -h/2],
        [-w/2, -d_dim/2,  h/2], [ w/2, -d_dim/2,  h/2], [ w/2,  d_dim/2,  h/2], [-w/2,  d_dim/2,  h/2],
    ])

    zeros_3d = [[0.0, 0.0, 0.0] for _ in range(21)]
    zeros_2d = [[-1.0, -1.0] for _ in range(21)]

    frames = []
    for i in range(n_frames):
        d = np.load(label_files[i])
        j3d_m = d["joint_3d"][0]
        j2d_px = d["joint_2d"][0]
        pose_y = d["pose_y"]
        pose_obj = pose_y[grasp_ind] if len(pose_y.shape) == 3 else pose_y

        R_obj = pose_obj[:3, :3]
        t_obj_m = pose_obj[:3, 3]
        t_obj_mm = t_obj_m * 1000.0

        wp_pos_three = (t_obj_mm - origin_wp) @ M_CV2GL.T
        R_three = M_CV2GL @ R_obj
        euler_three = Rot.from_matrix(R_three).as_euler("xyz", degrees=True).tolist()
        quat_three = Rot.from_matrix(R_three).as_quat().tolist()

        corners_cam_m = ((local_corners / 1000.0) @ R_obj.T) + t_obj_m
        wp_bbox_2d = project_to_norm_2d(corners_cam_m)
        wp_2d = project_to_norm_2d(t_obj_m.reshape(1, 3))[0]

        hand_valid = not np.all(j3d_m == -1.0)
        if hand_valid:
            mocap_rh_3d = ((j3d_m * 1000.0 - origin_wp) @ M_CV2GL.T).tolist()
            mocap_rh_2d = [[float(p[0] / IMG_W), float(p[1] / IMG_H)] for p in j2d_px]
        else:
            mocap_rh_3d = zeros_3d
            mocap_rh_2d = zeros_2d

        frames.append({
            "frame_idx": i,
            "time_sec": round(i / 30.0, 3),
            "rh_joints": zeros_3d,
            "lh_joints": zeros_3d,
            "rh_2d": zeros_2d,
            "lh_2d": zeros_2d,
            "workpiece_pos": wp_pos_three.tolist(),
            "workpiece_euler": euler_three,
            "workpiece_quat": quat_three,
            "wp_2d": wp_2d,
            "wp_bbox_2d": wp_bbox_2d,
            "elevation_mm": round(max(0.0, float(wp_pos_three[1])), 1),
            "mocap_available": True,
            "mocap_rh_joints": mocap_rh_3d,
            "mocap_rh_2d": mocap_rh_2d,
            "mocap_wp_pos": wp_pos_three.tolist(),
            "mocap_wp_euler": euler_three,
            "mocap_wp_quat": quat_three,
        })

    payload = {
        "clip_id": clip_id,
        "fps": 30.0,
        "duration_sec": round(n_frames / 30.0, 2),
        "total_frames": n_frames,
        "has_mocap_groundtruth": True,
        "dataset": "DexYCB (Chao et al., NVIDIA/UW CVPR 2021)",
        "sequence": f"{subject_name} / {seq_code}",
        "camera_serial": TARGET_CAM,
        "camera_intrinsics": {"fx": FX, "fy": FY, "cx": CX, "cy": CY, "width": IMG_W, "height": IMG_H},
        "origin_wp_cam_mm": origin_wp.tolist(),
        "camera_distance_mm": cam_dist_mm,
        "camera_pos": cam_pos_three,
        "camera_lookat": [0.0, 0.0, 0.0],
        "camera_fov": 42.6,
        "workpiece_name": ycb_info["name"],
        "workpiece_dims_mm": ycb_info["dims"],
        "workpiece_mass_g": ycb_info["mass_g"],
        "workpiece_physics": {
            "estimated_mass_g": ycb_info["mass_g"],
            "density_g_cm3": 1.2,
            "min_grip_force_n": round(max(2.0, ycb_info["mass_g"] * 0.015), 1),
        },
        "frames": frames,
    }
    with open(out_traj, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    meta_payload = {
        "id": clip_id,
        "title": f"DexYCB: {subject_name.split('-')[-1].capitalize()} {ycb_info['name']} ({seq_code})",
        "dataset": "DexYCB 8-Cam MoCap",
        "category": "DexYCB 8-Cam MoCap",
        "video_url": f"/data/clips/{clip_id}.mp4",
        "obj_url": obj_url,
        "has_mocap_groundtruth": True,
        "duration_sec": round(n_frames / 30.0, 2),
        "fps": 30.0,
        "total_frames": n_frames,
        "workpiece": f"{ycb_info['name']} ({w}x{d_dim}x{h}mm, {ycb_info['mass_g']}g)",
        "tool": "none",
        "action_verb": f"Right hand approaches, grasps, and lifts {ycb_info['name']}.",
        "goal_verb": "GRASP / LIFT",
        "grasp_taxonomy": "RH DexYCB Multi-View Grasp",
        "phases": [
            {"time_range": "0.0s - 0.7s", "name": "1. Approach & Pre-Grasp"},
            {"time_range": "0.7s - 1.5s", "name": "2. Contact & Lift"},
            {"time_range": f"1.5s - {round(n_frames/30.0, 2)}s", "name": "3. Transfer & Stabilization"},
        ],
    }
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)

    # Remove temporary raw JPGs after H.264 MP4 is encoded to save disk space (~4 MB/clip)
    for img_p in img_files:
        try:
            os.remove(img_p)
        except OSError:
            pass

    return True


def stream_subject_archive(subject_name: str, file_id: str, max_new: int) -> int:
    """Streams a Google Drive DexYCB subject tar.gz and extracts up to `max_new` sequences."""
    gdrive_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    req = urllib.request.Request(gdrive_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
        uuids = re.findall(r'name="uuid" value="([^"]+)"', html)
        if not uuids:
            raise RuntimeError(f"Could not obtain Google Drive download UUID for {subject_name}")
        uuid = uuids[0]

    dl_url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t&uuid={uuid}"
    stream = urllib.request.urlopen(urllib.request.Request(dl_url, headers={"User-Agent": "Mozilla/5.0"}))
    tar = tarfile.open(fileobj=stream, mode="r|gz")

    ingested = 0
    active_seq = None
    completed_seqs = set()

    for member in tar:
        parts = member.name.split("/")
        if len(parts) < 3 or not parts[1].startswith("2020"):
            continue
        seq_code = parts[1]

        # If we switched to a new sequence, compile the previous one
        if active_seq and active_seq != seq_code and active_seq not in completed_seqs:
            prev_dir = os.path.join(RAW_ROOT, f"dexycb_real_{active_seq}")
            if compile_sequence(prev_dir, active_seq, subject_name):
                ingested += 1
                completed_seqs.add(active_seq)
                print(f"  [OK] ({ingested}/{max_new}) Compiled {active_seq}", flush=True)
                if ingested >= max_new:
                    break

        active_seq = seq_code
        dest_dir = os.path.join(RAW_ROOT, f"dexycb_real_{seq_code}")
        out_traj = os.path.join(PROCESSED_DIR, f"dexycb_real_{seq_code}_trajectory.json")
        if os.path.isfile(out_traj):
            completed_seqs.add(seq_code)
            continue

        os.makedirs(dest_dir, exist_ok=True)
        if parts[2].endswith("meta.yml"):
            with open(os.path.join(dest_dir, "meta.yml"), "wb") as f:
                f.write(tar.extractfile(member).read())
        elif parts[2] == TARGET_CAM:
            fname = parts[-1]
            if (fname.startswith("labels_") and fname.endswith(".npz")) or (fname.startswith("color_") and fname.endswith(".jpg")):
                with open(os.path.join(dest_dir, fname), "wb") as f:
                    f.write(tar.extractfile(member).read())

    # Compile the final sequence in the archive stream
    if active_seq and active_seq not in completed_seqs and ingested < max_new:
        prev_dir = os.path.join(RAW_ROOT, f"dexycb_real_{active_seq}")
        if compile_sequence(prev_dir, active_seq, subject_name):
            ingested += 1
            print(f"  [OK] ({ingested}/{max_new}) Compiled {active_seq}", flush=True)

    return ingested


def main():
    parser = argparse.ArgumentParser(description="Batch DexYCB sequence ingester (scales to 300+ clips).")
    parser.add_argument("--max-sequences", type=int, default=10, help="Maximum new sequences to ingest.")
    parser.add_argument("--subjects", nargs="+", default=["20200709-subject-01"], help="DexYCB subjects to stream.")
    args = parser.parse_args()

    os.makedirs(CLIPS_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(RAW_ROOT, exist_ok=True)
    preextract_all_ycb_cad_models()

    total = 0
    for subj in args.subjects:
        if total >= args.max_sequences:
            break
        fid = SUBJECT_ARCHIVES.get(subj)
        if not fid:
            print(f"[!] Unknown subject {subj}, skipping.")
            continue
        print(f"[*] Streaming {subj} (target: {args.max_sequences - total} new sequences)...")
        total += stream_subject_archive(subj, fid, args.max_sequences - total)

    print(f"[OK] Batch ingestion complete. Total newly compiled sequences: {total}")


if __name__ == "__main__":
    main()
