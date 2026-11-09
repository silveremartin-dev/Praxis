"""
Synthetic Video & Ground Truth Trajectory Generator for Praxis.
Creates authentic training/evaluation sequences using MANO continuous dermis and
DexGraspNet biological kinematic trajectories.
Outputs:
- MP4 video clip (1280x720 @ 30 fps)
- Ground truth 3D joints and poses JSON (for Sim-to-Real benchmark and training)
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
import json
import cv2
import numpy as np
import torch
import trimesh
import smplx

from src.sim_to_real.grasp_motion_taxonomy import (
    CANONICAL_POSES,
    generate_multi_pose_sequence
)

# Output directories
DATA_DIR = "data/synthetic_sequences"
os.makedirs(DATA_DIR, exist_ok=True)

OUT_DIR = r"C:\Users\silve\.gemini\antigravity\brain\5eb7cf8d-a6d8-47a0-ad1d-925676cd6bf3"
os.makedirs(OUT_DIR, exist_ok=True)

# Camera specifications
CAM_W, CAM_H = 1280, 720
CAM_FOVY = 45.0 # degrees
F_PIX = (CAM_H / 2.0) / np.tan(np.radians(CAM_FOVY / 2.0))
CX = CAM_W / 2.0
CY = CAM_H / 2.0

K = np.array([
    [F_PIX, 0, CX],
    [0, F_PIX, CY],
    [0, 0, 1]
], dtype=np.float32)

def project_points(pts_3d):
    """Projects 3D points (Z forward) into 2D camera pixels."""
    x, y, z = pts_3d[:, 0], pts_3d[:, 1], pts_3d[:, 2]
    u = CX + F_PIX * (x / z)
    v = CY + F_PIX * (y / z)
    return np.stack([u, v], axis=-1)

def generate_synthetic_sequence(
    seq_name="seq_01_precision_pinch",
    pose_keys=["RESTING_PHYSIOLOGICAL", "PRECISION_PINCH", "RESTING_PHYSIOLOGICAL"],
    frames_per_trans=45,
    is_right=True
):
    print(f"\n[GENERATOR] Synthesizing sequence '{seq_name}' ({len(pose_keys)-1} transitions)...")
    
    # 1. Load MANO Model
    mano = smplx.create('data', model_type='mano', is_rhand=is_right, use_pca=False, flat_hand_mean=False)
    
    # 2. Generate smooth continuous C^2 trajectory
    trajectory = generate_multi_pose_sequence(pose_keys, frames_per_transition=frames_per_trans)
    total_frames = len(trajectory)
    print(f"Generated {total_frames} frames ({total_frames/30.0:.1f}s at 30 fps)")

    # Video Writer
    video_path = os.path.join(DATA_DIR, f"{seq_name}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(video_path, fourcc, 30.0, (CAM_W, CAM_H))

    ground_truth_data = {
        "sequence_name": seq_name,
        "is_right_hand": is_right,
        "total_frames": total_frames,
        "fps": 30.0,
        "camera_matrix_K": K.tolist(),
        "frames": []
    }

    sample_frames = []

    # Camera root transformation: Hand centered at (0.0, 0.05, 0.48) m
    # Natural tabletop orientation: hand angled towards camera
    R_base = trimesh.transformations.euler_matrix(np.radians(-25), np.radians(20), np.radians(75))[:3, :3]
    T_base = np.array([0.0, 0.04, 0.48])

    HAND_LEN_TARGET_M = 0.184 # Invariant adult hand length

    for f_idx in range(total_frames):
        pose_t = torch.from_numpy(trajectory[f_idx]).unsqueeze(0)
        
        # MANO forward kinematics
        out = mano(hand_pose=pose_t)
        verts = out.vertices[0].detach().cpu().numpy()
        joints = out.joints[0].detach().cpu().numpy()
        faces = mano.faces

        # Scale to invariant adult 184 mm length
        curr_len = np.linalg.norm(joints[9] - joints[0])
        scale = HAND_LEN_TARGET_M / max(curr_len, 0.01)
        verts = verts * scale
        joints = joints * scale

        # Small physiological wrist sway across time (natural biological motion)
        sway_y = 0.005 * np.sin(2.0 * np.pi * f_idx / total_frames)
        sway_z = 0.003 * np.cos(2.0 * np.pi * f_idx / total_frames)
        T_t = T_base + np.array([0.0, sway_y, sway_z])

        # World transform
        verts_world = (verts @ R_base.T) + T_t
        joints_world = (joints @ R_base.T) + T_t

        # 2D Projections
        verts_2d = project_points(verts_world).astype(np.int32)
        joints_2d = project_points(joints_world).astype(np.int32)

        # Render Canvas
        canvas = np.ones((CAM_H, CAM_W, 3), dtype=np.uint8) * 238
        
        # Subtle studio gradient
        for y in range(CAM_H):
            val = int(238 - 18 * (y / CAM_H))
            canvas[y, :] = (val, val, val + 2)

        # Draw Table Perspective Grid
        for gy in range(480, 720, 35):
            cv2.line(canvas, (80, gy), (1200, gy), (210, 212, 218), 1, cv2.LINE_AA)
        for gx in range(120, 1160, 80):
            cv2.line(canvas, (gx - 120, 720), (gx + 60, 480), (210, 212, 218), 1, cv2.LINE_AA)

        # Draw MANO continuous skin faces (backface culled)
        for face in faces:
            v0, v1, v2 = verts_world[face]
            normal = np.cross(v1 - v0, v2 - v0)
            if normal[2] < 0: # Facing camera
                pts = verts_2d[face]
                # Lighting calculation
                light_dir = np.array([0.2, -0.6, -0.7])
                light_dir /= np.linalg.norm(light_dir)
                norm_unit = normal / (np.linalg.norm(normal) + 1e-6)
                diffuse = max(0.2, -np.dot(norm_unit, light_dir))
                
                # Base skin tone modulated by lighting
                b = int(np.clip(165 * diffuse + 45, 0, 255))
                g = int(np.clip(185 * diffuse + 45, 0, 255))
                r = int(np.clip(225 * diffuse + 30, 0, 255))
                cv2.fillConvexPoly(canvas, pts, (b, g, r), cv2.LINE_AA)

        # Render internal kinematic bone lines
        bone_pairs = [
            (0, 1), (1, 2), (2, 3),        # Index
            (0, 4), (4, 5), (5, 6),        # Middle
            (0, 7), (7, 8), (8, 9),        # Pinky
            (0, 10), (10, 11), (11, 12),   # Ring
            (0, 13), (13, 14), (14, 15)    # Thumb
        ]
        for a, b in bone_pairs:
            if a < len(joints_2d) and b < len(joints_2d):
                p1 = tuple(joints_2d[a])
                p2 = tuple(joints_2d[b])
                cv2.line(canvas, p1, p2, (40, 140, 240), 2, cv2.LINE_AA)

        # Joint points
        for j_pt in joints_2d:
            cv2.circle(canvas, tuple(j_pt), 4, (0, 80, 220), -1, cv2.LINE_AA)

        # HUD annotations
        cv2.putText(canvas, f"Praxis Sim-to-Real Dataset | Sequence: {seq_name}", (30, 40),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (40, 45, 50), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Frame {f_idx+1:03d}/{total_frames} | DexGraspNet Motion Prior | 30 FPS", (30, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 110, 120), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Ground Truth 3D: MANO 778 verts + 16 Joints (mm scale calibrated)", (30, 92),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 140, 50), 1, cv2.LINE_AA)

        writer.write(canvas)

        # Record Ground Truth metadata (in mm and 2D pixel coordinates)
        frame_gt = {
            "frame_index": f_idx,
            "timestamp_sec": float(f_idx) / 30.0,
            "joints_3d_cam_mm": (joints_world * 1000.0).tolist(),
            "joints_2d_pixels": joints_2d.tolist(),
            "hand_pose_mano_45": trajectory[f_idx].tolist(),
            "wrist_translation_m": T_t.tolist()
        }
        ground_truth_data["frames"].append(frame_gt)

        # Capture keyframe previews (start, mid-pinch, end)
        if f_idx in [0, total_frames // 2, total_frames - 1]:
            sample_frames.append((f_idx, canvas.copy()))

    writer.release()
    print(f"[SAVED] Video clip: {video_path}")

    # Save Ground Truth JSON
    json_path = os.path.join(DATA_DIR, f"{seq_name}_gt.json")
    with open(json_path, "w") as f:
        json.dump(ground_truth_data, f, indent=2)
    print(f"[SAVED] Ground Truth JSON: {json_path}")

    return video_path, json_path, sample_frames

if __name__ == "__main__":
    # Generate Sequence 1: Precision Pinch
    v1, j1, samples1 = generate_synthetic_sequence(
        seq_name="seq_01_dexterous_pinch",
        pose_keys=["RESTING_PHYSIOLOGICAL", "PRECISION_PINCH", "RESTING_PHYSIOLOGICAL"],
        frames_per_trans=35,
        is_right=True
    )

    # Generate Sequence 2: Palmar Wrap / Power Grasp
    v2, j2, samples2 = generate_synthetic_sequence(
        seq_name="seq_02_palmar_power_wrap",
        pose_keys=["RESTING_PHYSIOLOGICAL", "POWER_CYLINDER", "RESTING_PHYSIOLOGICAL"],
        frames_per_trans=35,
        is_right=True
    )

    # Build Preview Collage Board
    collage = np.ones((720, 1280, 3), dtype=np.uint8) * 255
    # 4 sample panels (2x2 grid)
    p_a = cv2.resize(samples1[0][1], (630, 340), interpolation=cv2.INTER_AREA)
    p_b = cv2.resize(samples1[1][1], (630, 340), interpolation=cv2.INTER_AREA)
    p_c = cv2.resize(samples2[1][1], (630, 340), interpolation=cv2.INTER_AREA)
    p_d = cv2.resize(samples1[2][1], (630, 340), interpolation=cv2.INTER_AREA)

    collage[10:350, 10:640] = p_a
    collage[10:350, 650:1280] = p_b
    collage[360:700, 10:640] = p_c
    collage[360:700, 650:1280] = p_d

    board_path = os.path.join(OUT_DIR, "synthetic_training_sequences_board.jpg")
    cv2.imwrite(board_path, collage)
    print(f"[SUCCESS] Saved Synthetic Preview Board: {board_path}")
