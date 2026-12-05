"""
Parallel batch runner for the trained blind MonocularHandSolver (v3 Lifter) across all 300 DexYCB clips.
Populates `rh_joints`, `rh_2d`, `solver_metrics`, and per-frame MPJPE for every clip so Praxis Studio
displays the green Vision Solver hand + live error metrics on all 300 sequences.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

PROCESSED_DIR = os.path.join(REPO_ROOT, "data", "processed")
CLIPS_DIR = os.path.join(REPO_ROOT, "data", "clips")
FX, FY = 615.197998, 615.421997
CX, CY = 319.467987, 243.682999
M_CV2GL = np.diag([1.0, -1.0, -1.0])

_WORKER_SOLVER = None


def _init_worker():
    global _WORKER_SOLVER
    from src.pose_extraction.monocular_hand_solver import MonocularHandSolver
    _WORKER_SOLVER = MonocularHandSolver(use_learned_lifter=True)


def _process_one(tf: str):
    from src.pose_extraction.monocular_hand_solver import evaluate_against_mocap

    with open(tf, "r", encoding="utf-8") as f:
        traj = json.load(f)

    cid = traj["clip_id"]
    mp4_path = os.path.join(CLIPS_DIR, f"{cid}.mp4")
    if not os.path.isfile(mp4_path):
        return cid, None

    if "origin_wp_cam_mm" in traj:
        origin_wp = np.asarray(traj["origin_wp_cam_mm"], dtype=np.float64)
    else:
        origin_wp = -(M_CV2GL @ np.asarray(traj["camera_pos"], dtype=np.float64))

    res = _WORKER_SOLVER.solve_video(
        video_path=mp4_path, fx=FX, fy=FY, cx=CX, cy=CY, origin_wp_cam_mm=origin_wp
    )

    zeros_3d = [[0.0, 0.0, 0.0] for _ in range(21)]
    zeros_2d = [[-1.0, -1.0] for _ in range(21)]
    frames = traj["frames"]
    n = min(len(frames), res["n_frames"])

    ev = evaluate_against_mocap(
        solver_3d=res["rh_joints_3d"][:n],
        solver_2d=res["rh_joints_2d"][:n],
        mocap_3d=[frames[i].get("mocap_rh_joints", zeros_3d) for i in range(n)],
        mocap_2d=[frames[i].get("mocap_rh_2d", zeros_2d) for i in range(n)],
        img_w=res["width"],
        img_h=res["height"],
    )

    for i in range(n):
        frames[i]["rh_joints"] = res["rh_joints_3d"][i]
        frames[i]["rh_2d"] = res["rh_joints_2d"][i]
        frames[i]["lh_joints"] = zeros_3d
        frames[i]["lh_2d"] = zeros_2d
        pf = ev["per_frame"][i]
        frames[i]["mpjpe_3d_mm"] = pf["mpjpe_3d_mm"]
        frames[i]["root_rel_mpjpe_mm"] = pf["root_rel_mpjpe_mm"]
        frames[i]["error_2d_px"] = pf["error_2d_px"]

    traj["solver_metrics"] = {
        "solver_name": "Praxis Learned 3D Lifter v3 (3-Subject Trained)",
        "mocap_active_frames": ev["mocap_active_frames"],
        "tracked_overlap_frames": ev["tracked_overlap_frames"],
        "detection_rate_pct": ev["detection_rate_pct"],
        "mean_mpjpe_3d_mm": ev["mean_mpjpe_3d_mm"],
        "median_mpjpe_3d_mm": ev["median_mpjpe_3d_mm"],
        "mean_root_rel_mpjpe_mm": ev["mean_root_rel_mpjpe_mm"],
        "mean_error_2d_px": ev["mean_error_2d_px"],
    }

    with open(tf, "w", encoding="utf-8") as f:
        json.dump(traj, f)

    return cid, traj["solver_metrics"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--priority", nargs="*", default=["dexycb_real_20200709_142408"])
    args = parser.parse_args()

    all_files = sorted(glob.glob(os.path.join(PROCESSED_DIR, "dexycb_real_*_trajectory.json")))
    # Put priority clips first
    prio_set = {os.path.join(PROCESSED_DIR, f"{c}_trajectory.json") for c in args.priority}
    ordered = [f for f in all_files if f in prio_set] + [f for f in all_files if f not in prio_set]

    print(f"[*] Populating trained v3 Solver across {len(ordered)} DexYCB clips ({args.workers} workers)...", flush=True)
    done = 0
    abs_list, rel_list, px_list = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        futs = [ex.submit(_process_one, tf) for tf in ordered]
        for fut in as_completed(futs):
            cid, m = fut.result()
            done += 1
            if m and m["mean_mpjpe_3d_mm"] is not None:
                abs_list.append(m["mean_mpjpe_3d_mm"])
                rel_list.append(m["mean_root_rel_mpjpe_mm"])
                px_list.append(m["mean_error_2d_px"])
            if done <= 5 or done % 25 == 0 or done == len(ordered):
                if m:
                    print(f"  [{done}/{len(ordered)}] {cid} | 2D: {m['mean_error_2d_px']} px | Rel: {m['mean_root_rel_mpjpe_mm']} mm | Abs: {m['mean_mpjpe_3d_mm']} mm", flush=True)

    print(f"\n[OK] All {done} clips updated! Mean 2D: {np.mean(px_list):.2f} px | Mean Rel 3D: {np.mean(rel_list):.2f} mm | Mean Abs 3D: {np.mean(abs_list):.2f} mm", flush=True)


if __name__ == "__main__":
    main()
