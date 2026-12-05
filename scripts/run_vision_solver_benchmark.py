"""
Runs the blind MonocularHandSolver on all ingested DexYCB real videos,
evaluates exact 3D MPJPE (mm), Root-Relative 3D MPJPE (mm), and 2D Pixel Error (px)
against DexYCB 8-camera MoCap ground truth, and saves the results into each trajectory JSON.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.pose_extraction.monocular_hand_solver import MonocularHandSolver, evaluate_against_mocap

PROCESSED_DIR = os.path.join(REPO_ROOT, "data", "processed")
CLIPS_DIR = os.path.join(REPO_ROOT, "data", "clips")
RAW_ROOT = os.path.join(REPO_ROOT, "data", "benchmarks", "raw")

FX, FY = 615.197998, 615.421997
CX, CY = 319.467987, 243.682999
M_CV2GL = np.diag([1.0, -1.0, -1.0])


def get_origin_wp_cam_mm(traj_data: dict) -> np.ndarray:
    """Recovers the display origin (initial workpiece centroid in camera mm) from trajectory camera_pos."""
    if "origin_wp_cam_mm" in traj_data:
        return np.asarray(traj_data["origin_wp_cam_mm"], dtype=np.float64)
    # camera_pos in Three.js was computed as M_cv2gl @ (-origin_wp), so origin_wp = -(M_cv2gl @ camera_pos)
    cam_pos = np.asarray(traj_data["camera_pos"], dtype=np.float64)
    return -(M_CV2GL @ cam_pos)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", nargs="*", default=None, help="Specific clip IDs to run (defaults to all).")
    args = parser.parse_args()

    solver = MonocularHandSolver(use_learned_lifter=True)
    if args.clips:
        traj_files = [os.path.join(PROCESSED_DIR, f"{cid}_trajectory.json") for cid in args.clips if os.path.isfile(os.path.join(PROCESSED_DIR, f"{cid}_trajectory.json"))]
    else:
        traj_files = sorted(glob.glob(os.path.join(PROCESSED_DIR, "dexycb_real_*_trajectory.json")))
    print(f"[*] Running blind MonocularHandSolver (learned_lifter={solver.learned_lifter is not None}) on {len(traj_files)} DexYCB sequences...\n")

    zeros_3d = [[0.0, 0.0, 0.0] for _ in range(21)]
    zeros_2d = [[-1.0, -1.0] for _ in range(21)]

    summary_rows = []
    for tf in traj_files:
        with open(tf, "r", encoding="utf-8") as f:
            traj = json.load(f)

        clip_id = traj["clip_id"]
        mp4_path = os.path.join(CLIPS_DIR, f"{clip_id}.mp4")
        if not os.path.isfile(mp4_path):
            print(f"[!] Missing video {mp4_path}, skipping.")
            continue

        origin_wp = get_origin_wp_cam_mm(traj)

        # 1. Blind 2D -> 3D Vision Solve (pixels + intrinsics ONLY)
        res = solver.solve_video(
            video_path=mp4_path,
            fx=FX,
            fy=FY,
            cx=CX,
            cy=CY,
            origin_wp_cam_mm=origin_wp,
        )

        frames = traj["frames"]
        n = min(len(frames), res["n_frames"])

        mocap_3d_seq = [frames[i].get("mocap_rh_joints", zeros_3d) for i in range(n)]
        mocap_2d_seq = [frames[i].get("mocap_rh_2d", zeros_2d) for i in range(n)]

        # 2. Honest evaluation against MoCap Ground Truth
        eval_res = evaluate_against_mocap(
            solver_3d=res["rh_joints_3d"][:n],
            solver_2d=res["rh_joints_2d"][:n],
            mocap_3d=mocap_3d_seq,
            mocap_2d=mocap_2d_seq,
            img_w=res["width"],
            img_h=res["height"],
        )

        # 3. Write solver predictions + per-frame errors into trajectory JSON
        for i in range(n):
            frames[i]["rh_joints"] = res["rh_joints_3d"][i]
            frames[i]["rh_2d"] = res["rh_joints_2d"][i]
            frames[i]["lh_joints"] = zeros_3d
            frames[i]["lh_2d"] = zeros_2d
            pf = eval_res["per_frame"][i]
            frames[i]["mpjpe_3d_mm"] = pf["mpjpe_3d_mm"]
            frames[i]["root_rel_mpjpe_mm"] = pf["root_rel_mpjpe_mm"]
            frames[i]["error_2d_px"] = pf["error_2d_px"]

        traj["solver_metrics"] = {
            "solver_name": eval_res["solver_name"],
            "mocap_active_frames": eval_res["mocap_active_frames"],
            "tracked_overlap_frames": eval_res["tracked_overlap_frames"],
            "detection_rate_pct": eval_res["detection_rate_pct"],
            "mean_mpjpe_3d_mm": eval_res["mean_mpjpe_3d_mm"],
            "median_mpjpe_3d_mm": eval_res["median_mpjpe_3d_mm"],
            "mean_root_rel_mpjpe_mm": eval_res["mean_root_rel_mpjpe_mm"],
            "mean_error_2d_px": eval_res["mean_error_2d_px"],
        }

        with open(tf, "w", encoding="utf-8") as f:
            json.dump(traj, f)

        m = traj["solver_metrics"]
        summary_rows.append((clip_id, m))
        print(
            f"  [{clip_id}] Tracked: {m['tracked_overlap_frames']}/{m['mocap_active_frames']} "
            f"({m['detection_rate_pct']}%) | 2D Err: {m['mean_error_2d_px']} px | "
            f"Root-Rel 3D MPJPE: {m['mean_root_rel_mpjpe_mm']} mm | "
            f"Abs 3D MPJPE: {m['mean_mpjpe_3d_mm']} mm"
        )

    if summary_rows:
        abs_all = [m["mean_mpjpe_3d_mm"] for _, m in summary_rows if m["mean_mpjpe_3d_mm"] is not None]
        rel_all = [m["mean_root_rel_mpjpe_mm"] for _, m in summary_rows if m["mean_root_rel_mpjpe_mm"] is not None]
        px_all = [m["mean_error_2d_px"] for _, m in summary_rows if m["mean_error_2d_px"] is not None]
        det_all = [m["detection_rate_pct"] for _, m in summary_rows]
        print("\n" + "=" * 72)
        print(f"AGGREGATE BENCHMARK ({len(summary_rows)} DexYCB real sequences)")
        print(f"  Mean Tracking Rate      : {np.mean(det_all):.1f}%")
        print(f"  Mean 2D Pixel Error     : {np.mean(px_all):.2f} px")
        print(f"  Mean Root-Rel 3D MPJPE  : {np.mean(rel_all):.2f} mm (median: {np.median(rel_all):.2f} mm)")
        print(f"  Mean Absolute 3D MPJPE  : {np.mean(abs_all):.2f} mm (median: {np.median(abs_all):.2f} mm)")
        print("=" * 72)

    print("\n[OK] Blind vision solver evaluation complete.")


if __name__ == "__main__":
    main()
