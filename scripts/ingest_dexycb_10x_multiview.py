"""
10x Multi-View DexYCB Streaming Ingester (`scripts/ingest_dexycb_10x_multiview.py`).

Streams official DexYCB subject archives (subjects 01..04) across ALL 8 calibrated camera views
(4 subjects x 100 sequences x 8 cameras = 3,200 real monocular sequences, >10x our 300 baseline).

For each (sequence, camera_view):
1. Decodes RGB frames in memory (zero temporary JPG bloat) and runs MediaPipe HandLandmarker.
2. Extracts exact 152-dim pure monocular vision features + wrist rays using that camera's true intrinsics.
3. Pairs with multi-view MoCap 3D hand joints (mm) and object 6-DoF pose (for mass LeRobot export).
4. Saves resumable per-subject compressed shards under `data/processed/dexycb_10x_shards/{subject}.npz`.
"""

import argparse
import io
import os
import re
import tarfile
import time
import urllib.request
from typing import Dict, List

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import yaml

import sys
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.pose_extraction.learned_3d_lifter import extract_vision_features

MODEL_PATH = os.path.join(REPO_ROOT, "data", "models", "hand_landmarker.task")
SHARDS_DIR = os.path.join(REPO_ROOT, "data", "processed", "dexycb_10x_shards")

# Official DexYCB Subject Google Drive Archive IDs (100 seqs x 8 cams = 800 sequences each)
SUBJECT_ARCHIVES: Dict[str, str] = {
    "20200709-subject-01": "1Ehh92wDE3CWAiKG7E9E73HjN2Xk2XfEk",
    "20200813-subject-02": "1Uo7MLqTbXEa-8s7YQZ3duugJ1nXFEo62",
    "20200820-subject-03": "1FkUxas8sv8UcVGgAzmSZlJw1eI5W5CXq",
    "20200903-subject-04": "14up6qsTpvgEyqOQ5hir-QbjMB_dHfdpA",
}

# Exact calibrated 640x480 RGB intrinsics for all 8 DexYCB RealSense cameras
CAMERA_INTRINSICS: Dict[str, Dict[str, float]] = {
    "932122061900": {"fx": 615.697754, "fy": 614.354919, "cx": 315.191101, "cy": 242.031326},
    "932122062010": {"fx": 615.701782, "fy": 614.456360, "cx": 321.163177, "cy": 239.023605},
    "840412060917": {"fx": 621.796997, "fy": 621.402893, "cx": 302.413696, "cy": 236.884338},
    "932122060857": {"fx": 612.274719, "fy": 610.938599, "cx": 313.376068, "cy": 238.704102},
    "932122060861": {"fx": 613.076233, "fy": 611.998962, "cx": 313.027985, "cy": 245.008652},
    "839512060362": {"fx": 616.249512, "fy": 615.876648, "cx": 321.613892, "cy": 244.828094},
    "836212060125": {"fx": 616.640869, "fy": 616.258179, "cx": 308.548096, "cy": 248.523102},
    "841412060263": {"fx": 615.357422, "fy": 615.207275, "cx": 322.173340, "cy": 238.353409},
}


def process_camera_buffer(
    detector,
    cam_id: str,
    seq_code: str,
    ycb_class_id: int,
    grasp_ind: int,
    jpg_map: Dict[int, bytes],
    lbl_map: Dict[int, bytes],
) -> Dict:
    """Runs MediaPipe + MoCap pairing on one (seq_code, cam_id) view."""
    intr = CAMERA_INTRINSICS.get(cam_id, CAMERA_INTRINSICS["932122060861"])
    fx, fy, cx, cy = intr["fx"], intr["fy"], intr["cx"], intr["cy"]

    frame_ids = sorted(set(jpg_map.keys()) & set(lbl_map.keys()))
    # Keep full 30fps on canonical benchmark camera; 15fps (stride=2) on the 7 extra views for 2x throughput
    if cam_id != "932122060861":
        frame_ids = frame_ids[::2]
    feats_list = []
    rays_list = []
    gt3d_list = []
    wp_pose_list = []

    for fid in frame_ids:
        npz_data = np.load(io.BytesIO(lbl_map[fid]))
        j3d = npz_data["joint_3d"][0]  # (21, 3) meters
        if np.all(j3d == -1) or not np.any(np.abs(j3d) > 1e-4):
            continue

        arr = np.frombuffer(jpg_map[fid], dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not (res.hand_landmarks and res.hand_world_landmarks):
            continue

        lm2 = res.hand_landmarks[0]
        lm3 = res.hand_world_landmarks[0]
        pts_2d_px = np.array([[p.x * w, p.y * h] for p in lm2], dtype=np.float64)
        pts_world_m = np.array([[p.x, p.y, p.z] for p in lm3], dtype=np.float64)

        feat = extract_vision_features(pts_2d_px, pts_world_m, fx, fy, cx, cy)
        ray = np.array([(pts_2d_px[0, 0] - cx) / fx, (pts_2d_px[0, 1] - cy) / fy], dtype=np.float32)

        pose_y = npz_data["pose_y"]
        p_obj = pose_y[grasp_ind] if len(pose_y.shape) == 3 and grasp_ind < pose_y.shape[0] else pose_y[0]

        feats_list.append(feat)
        rays_list.append(ray)
        gt3d_list.append((j3d * 1000.0).astype(np.float32))
        wp_pose_list.append(p_obj[:3, :4].astype(np.float32))

    if len(feats_list) < 10:
        return {}

    return {
        "key": f"{seq_code}__{cam_id}",
        "seq_code": seq_code,
        "cam_id": cam_id,
        "ycb_class_id": int(ycb_class_id),
        "feats": np.stack(feats_list, axis=0),
        "rays": np.stack(rays_list, axis=0),
        "gt3d": np.stack(gt3d_list, axis=0),
        "wp_pose": np.stack(wp_pose_list, axis=0),
    }


def stream_subject_all_cameras(subject_name: str, file_id: str, max_seqs: int = 100) -> str:
    os.makedirs(SHARDS_DIR, exist_ok=True)
    shard_path = os.path.join(SHARDS_DIR, f"{subject_name}.npz")
    if os.path.isfile(shard_path):
        print(f"[SKIP] Shard already exists: {shard_path}", flush=True)
        return shard_path

    t0 = time.time()
    print(f"[*] Streaming {subject_name} (ALL 8 cameras, up to {max_seqs} base seqs = {max_seqs * 8} views)...", flush=True)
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

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.25,
        min_hand_presence_confidence=0.25,
        min_tracking_confidence=0.25,
    )

    shard_dict: Dict[str, np.ndarray] = {}
    views_count = 0
    total_frames = 0
    base_seqs_done = 0

    active_seq = None
    active_meta: Dict = {}
    cam_jpgs: Dict[str, Dict[int, bytes]] = {}
    cam_lbls: Dict[str, Dict[int, bytes]] = {}

    def flush_sequence(detector):
        nonlocal views_count, total_frames, base_seqs_done
        if not active_seq or not cam_jpgs:
            return
        ycb_ids = active_meta.get("ycb_ids", [13])
        grasp_ind = int(active_meta.get("ycb_grasp_ind", 0))
        ycb_class_id = ycb_ids[grasp_ind] if grasp_ind < len(ycb_ids) else ycb_ids[0]

        for cid in sorted(cam_jpgs.keys()):
            out = process_camera_buffer(
                detector, cid, active_seq, ycb_class_id, grasp_ind,
                cam_jpgs[cid], cam_lbls.get(cid, {})
            )
            if out:
                k = out["key"]
                shard_dict[f"{k}__feats"] = out["feats"]
                shard_dict[f"{k}__rays"] = out["rays"]
                shard_dict[f"{k}__gt3d"] = out["gt3d"]
                shard_dict[f"{k}__wp"] = out["wp_pose"]
                shard_dict[f"{k}__meta"] = np.array([out["ycb_class_id"]], dtype=np.int32)
                views_count += 1
                total_frames += len(out["feats"])

        base_seqs_done += 1
        if base_seqs_done % 5 == 0 or base_seqs_done == 1:
            elapsed = time.time() - t0
            print(
                f"  [{subject_name}] {base_seqs_done}/{max_seqs} base seqs -> "
                f"{views_count} camera views ({total_frames} frames) in {elapsed:.0f}s",
                flush=True,
            )

    with mp_vision.HandLandmarker.create_from_options(options) as detector:
        for member in tar:
            if not member.isfile():
                continue
            parts = member.name.split("/")
            if len(parts) < 3 or not parts[1].startswith("2020"):
                continue
            seq_code = parts[1]

            if active_seq is not None and seq_code != active_seq:
                flush_sequence(detector)
                cam_jpgs.clear()
                cam_lbls.clear()
                active_meta = {}
                if base_seqs_done >= max_seqs:
                    break

            active_seq = seq_code
            if parts[2] == "meta.yml":
                active_meta = yaml.safe_load(tar.extractfile(member).read()) or {}
            elif parts[2] in CAMERA_INTRINSICS and len(parts) >= 4:
                cid = parts[2]
                fname = parts[3]
                if fname.startswith("color_") and fname.endswith(".jpg"):
                    fid = int(fname[6:-4])
                    cam_jpgs.setdefault(cid, {})[fid] = tar.extractfile(member).read()
                elif fname.startswith("labels_") and fname.endswith(".npz"):
                    fid = int(fname[7:-4])
                    cam_lbls.setdefault(cid, {})[fid] = tar.extractfile(member).read()

        if base_seqs_done < max_seqs:
            flush_sequence(detector)

    tar.close()
    np.savez_compressed(shard_path, **shard_dict)
    elapsed = time.time() - t0
    print(
        f"[OK] Saved {shard_path}: {views_count} views, {total_frames} frames in {elapsed:.1f}s",
        flush=True,
    )
    return shard_path


def main():
    parser = argparse.ArgumentParser(description="Stream 10x multi-view DexYCB dataset (up to 3,200 sequences).")
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=list(SUBJECT_ARCHIVES.keys()),
        help="DexYCB subject names to stream.",
    )
    parser.add_argument("--max-seqs-per-subject", type=int, default=100)
    args = parser.parse_args()

    for subj in args.subjects:
        fid = SUBJECT_ARCHIVES.get(subj)
        if not fid:
            print(f"[!] Unknown subject {subj}")
            continue
        stream_subject_all_cameras(subj, fid, max_seqs=args.max_seqs_per_subject)


if __name__ == "__main__":
    main()
