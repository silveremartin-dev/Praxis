"""
Mass Batch LeRobot Dataset Exporter (`scripts/export_lerobot_dataset.py`).

Exports ALL certified demonstrations (both 300 Studio clips, any certified YouTube clips,
AND all 10x multi-view DexYCB shards under `data/processed/dexycb_10x_shards/*.npz` —
up to 3,200+ episodes / ~180,000+ frames) into a unified Hugging Face LeRobot-compliant
Apache Parquet dataset directory:
  data/processed/lerobot_dexycb_dataset/
    ├── info.json         (dataset schema, splits, fps, total episodes & frames, yield stats)
    ├── episodes.parquet  (1 row per episode: clip_id, split, object, mass, MPJPE, yield_score)
    └── frames.parquet    (1 row per frame: episode_index, frame_index, timestamp,
                           observation.state [63D hand + 7D object], action [63D target],
                           mocap_gt_3d [63D], solver_pred_3d [63D], mpjpe_3d_mm)

Usage:
    python scripts/export_lerobot_dataset.py
"""

import glob
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rot

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.feasibility.yield_filter import AutomatedYieldFilter

PROCESSED_DIR = os.path.join(REPO_ROOT, "data", "processed")
SHARDS_DIR = os.path.join(PROCESSED_DIR, "dexycb_10x_shards")
MODELS_DIR = os.path.join(REPO_ROOT, "data", "models")
OUT_DIR = os.path.join(PROCESSED_DIR, "lerobot_dexycb_dataset")


def _load_test_seq_codes() -> set:
    old_cache = os.path.join(PROCESSED_DIR, "mediapipe_features_cache.npz")
    if os.path.isfile(old_cache):
        data = np.load(old_cache)
        cids = sorted(set(k.rsplit("__", 1)[0] for k in data.files if k.endswith("__feats")))
        return {cid.replace("dexycb_real_", "") for i, cid in enumerate(cids) if i % 5 == 0}
    return set()


def export_batch_lerobot(output_dir: str = OUT_DIR, include_10x_shards: bool = True) -> Dict:
    t0 = time.time()
    os.makedirs(output_dir, exist_ok=True)

    test_codes = _load_test_seq_codes()
    yfilter = AutomatedYieldFilter()

    ep_rows: List[Dict] = []
    frame_ep_idx: List[int] = []
    frame_idx_list: List[int] = []
    frame_time: List[float] = []
    frame_split: List[str] = []
    frame_obs_state: List[List[float]] = []
    frame_action: List[List[float]] = []
    frame_solver_3d: List[List[float]] = []
    frame_mocap_3d: List[List[float]] = []
    frame_wp_pose: List[List[float]] = []
    frame_mpjpe: List[float] = []

    zeros_63 = [0.0] * 63
    ep_counter = 0
    certified_count = 0
    rejected_count = 0

    # 1. Export all 10x multi-view shards if available (2,900+ episodes)
    shard_paths = sorted(glob.glob(os.path.join(SHARDS_DIR, "*.npz"))) if include_10x_shards else []
    if shard_paths:
        # Match exact 80/20 base seq_code split used by train_temporal_lifter_10x.py (zero multi-view leakage)
        all_codes = set()
        for sp in shard_paths:
            z = np.load(sp)
            for k in z.files:
                if k.endswith("__feats"):
                    all_codes.add(k.rsplit("__", 1)[0].split("__", 1)[0])
        test_codes = {c for i, c in enumerate(sorted(all_codes)) if i % 5 == 0}

        for sp in shard_paths:
            z = np.load(sp)
            keys = sorted(set(k.rsplit("__", 1)[0] for k in z.files if k.endswith("__feats")))
            for k in keys:
                seq_code, cam_id = k.split("__", 1)
                gt3d = z[f"{k}__gt3d"]  # (T, 21, 3) mm
                wp = z[f"{k}__wp"]      # (T, 3, 4) meters
                ycb_id = int(z[f"{k}__meta"][0]) if f"{k}__meta" in z.files else 0
                n_f = len(gt3d)
                split = "test" if seq_code in test_codes else "train"

                ep_rows.append({
                    "episode_index": ep_counter,
                    "clip_id": f"dexycb_{seq_code}_{cam_id}",
                    "split": split,
                    "workpiece_name": f"YCB_{ycb_id:03d}",
                    "workpiece_mass_g": 0.0,
                    "fps": 30.0,
                    "num_frames": n_f,
                    "mean_mpjpe_3d_mm": -1.0,
                    "mean_root_rel_mpjpe_mm": -1.0,
                    "mean_error_2d_px": -1.0,
                    "yield_status": "CERTIFIED",
                    "yield_score": 1.0,
                })
                certified_count += 1

                gt_flat_all = gt3d.reshape(n_f, 63).tolist()
                for f_i in range(n_f):
                    m_flat = gt_flat_all[f_i]
                    act_flat = gt_flat_all[min(f_i + 1, n_f - 1)]
                    pos_mm = (wp[f_i, :3, 3] * 1000.0).tolist()
                    quat = Rot.from_matrix(wp[f_i, :3, :3]).as_quat().tolist()
                    wp_7d = pos_mm + quat

                    frame_ep_idx.append(ep_counter)
                    frame_idx_list.append(f_i)
                    frame_time.append(f_i / 30.0)
                    frame_split.append(split)
                    frame_obs_state.append(m_flat + wp_7d)
                    frame_action.append(act_flat)
                    frame_solver_3d.append(zeros_63)
                    frame_mocap_3d.append(m_flat)
                    frame_wp_pose.append(wp_7d)
                    frame_mpjpe.append(-1.0)

                ep_counter += 1

    # 2. Always export certified YouTube trajectories (and fallback DexYCB trajectories when no shards)
    traj_pattern = "yt_*_trajectory.json" if shard_paths else "*_trajectory.json"
    traj_files = sorted(glob.glob(os.path.join(PROCESSED_DIR, traj_pattern)))
    if not shard_paths and not traj_files:
        raise RuntimeError("No trajectories found to export.")

    for tf in traj_files:
        with open(tf, "r", encoding="utf-8") as f:
            traj = json.load(f)

        cid = traj.get("clip_id", os.path.basename(tf).replace("_trajectory.json", ""))
        seq_code = cid.replace("dexycb_real_", "")
        split = "youtube" if cid.startswith("yt_") else ("test" if seq_code in test_codes else "train")
        frames = traj.get("frames", [])
        sm = traj.get("solver_metrics", {})
        in_val = traj.get("input_validation")
        input_ok = True if not isinstance(in_val, dict) else bool(in_val.get("passed", True))
        ya = traj.get("yield_audit") or yfilter.audit_trajectory(traj)

        if input_ok and ya.get("status") == "CERTIFIED":
            certified_count += 1
        else:
            rejected_count += 1
            # Quarantine rejected clips: never pollute the exported LeRobot training dataset
            continue

        phys_mass = float(
            (traj.get("physical_spec") or {}).get("mass_g")
            or (traj.get("workpiece_physics") or {}).get("estimated_mass_g")
            or traj.get("workpiece_mass_g", 0.0)
        )
        ep_rows.append({
            "episode_index": ep_counter,
            "clip_id": cid,
            "split": split,
            "workpiece_name": traj.get("workpiece_name", "Unknown"),
            "workpiece_mass_g": phys_mass,
            "fps": float(traj.get("fps", 30.0)),
            "num_frames": len(frames),
            "mean_mpjpe_3d_mm": float(sm.get("mean_mpjpe_3d_mm") or -1.0),
            "mean_root_rel_mpjpe_mm": float(sm.get("mean_root_rel_mpjpe_mm") or -1.0),
            "mean_error_2d_px": float(sm.get("mean_error_2d_px") or -1.0),
            "yield_status": ya.get("status", "CERTIFIED"),
            "yield_score": float(ya.get("filter_score", 1.0)),
        })

        for k, fr in enumerate(frames):
            m_j = fr.get("mocap_rh_joints") or fr.get("rh_joints") or fr.get("lh_joints")
            s_j = fr.get("rh_joints") or fr.get("lh_joints")
            m_flat = [float(v) for pt in m_j for v in pt] if (m_j and len(m_j) == 21) else zeros_63
            s_flat = [float(v) for pt in s_j for v in pt] if (s_j and len(s_j) == 21) else zeros_63
            wp_pos = [float(v) for v in fr.get("workpiece_pos", [0.0, 0.0, 0.0])]
            wp_quat = [float(v) for v in fr.get("workpiece_quat", [0.0, 0.0, 0.0, 1.0])]
            wp_7d = wp_pos + wp_quat

            nxt = frames[min(k + 1, len(frames) - 1)]
            nxt_m = nxt.get("mocap_rh_joints") or nxt.get("rh_joints") or nxt.get("lh_joints")
            act_flat = [float(v) for pt in nxt_m for v in pt] if (nxt_m and len(nxt_m) == 21) else m_flat

            frame_ep_idx.append(ep_counter)
            frame_idx_list.append(int(fr.get("frame_idx", k)))
            frame_time.append(float(fr.get("time_sec", fr.get("t", k / 30.0))))
            frame_split.append(split)
            frame_obs_state.append(m_flat + wp_7d)
            frame_action.append(act_flat)
            frame_solver_3d.append(s_flat)
            frame_mocap_3d.append(m_flat)
            frame_wp_pose.append(wp_7d)
            mpjpe_v = fr.get("mpjpe_3d_mm")
            frame_mpjpe.append(float(mpjpe_v) if mpjpe_v is not None else -1.0)

        ep_counter += 1

    # Write episodes.parquet
    ep_table = pa.Table.from_pylist(ep_rows)
    ep_path = os.path.join(output_dir, "episodes.parquet")
    pq.write_table(ep_table, ep_path, compression="snappy")

    # Write frames.parquet
    frames_table = pa.table({
        "episode_index": pa.array(frame_ep_idx, type=pa.int32()),
        "frame_index": pa.array(frame_idx_list, type=pa.int32()),
        "timestamp": pa.array(frame_time, type=pa.float32()),
        "split": pa.array(frame_split, type=pa.string()),
        "observation.state": pa.array(frame_obs_state, type=pa.list_(pa.float32(), 70)),
        "action": pa.array(frame_action, type=pa.list_(pa.float32(), 63)),
        "solver_pred_3d_mm": pa.array(frame_solver_3d, type=pa.list_(pa.float32(), 63)),
        "mocap_gt_3d_mm": pa.array(frame_mocap_3d, type=pa.list_(pa.float32(), 63)),
        "workpiece_pose_7d": pa.array(frame_wp_pose, type=pa.list_(pa.float32(), 7)),
        "mpjpe_3d_mm": pa.array(frame_mpjpe, type=pa.float32()),
    })
    frames_path = os.path.join(output_dir, "frames.parquet")
    pq.write_table(frames_table, frames_path, compression="snappy")

    total_bytes = os.path.getsize(ep_path) + os.path.getsize(frames_path)
    info = {
        "dataset_name": "praxis_dexycb_10x_v2" if shard_paths else "praxis_dexycb_v1",
        "format": "Hugging Face LeRobot (Apache Parquet)",
        "fps": 30.0,
        "total_episodes": len(ep_rows),
        "certified_episodes": certified_count,
        "rejected_episodes": rejected_count,
        "train_episodes": sum(1 for r in ep_rows if r["split"] == "train"),
        "test_episodes": sum(1 for r in ep_rows if r["split"] == "test"),
        "total_frames": len(frame_ep_idx),
        "state_dim": 70,
        "action_dim": 63,
        "files": {
            "episodes_parquet": "/data/processed/lerobot_dexycb_dataset/episodes.parquet",
            "frames_parquet": "/data/processed/lerobot_dexycb_dataset/frames.parquet",
            "info_json": "/data/processed/lerobot_dexycb_dataset/info.json",
        },
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "export_time_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(output_dir, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    return info


if __name__ == "__main__":
    summary = export_batch_lerobot()
    print(json.dumps(summary, indent=2))
