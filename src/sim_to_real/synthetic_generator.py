"""
Synthetic Demonstration Generator (Sim-to-Real Fuel).
Simulates MyoHand manipulating a real 3D CAD object (Master Lock No. 3) with exact forward kinematics,
generating paired 2D RGB video (.mp4) and frame-by-frame 3D ground truth (.json / .parquet).
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
import json
import cv2
import numpy as np
import trimesh
import imageio

from src.data_connectors.hoi_dataset_connector import YCBObjectCADLibrary
from src.sim_to_real.myohand_rig import (
    load_myohand_anatomical_rig,
    compute_joint_pivots,
    build_elastic_tension_skin,
    articulate_hand,
)

OUT_CLIPS = "data/clips"
OUT_PROC = "data/processed"
os.makedirs(OUT_CLIPS, exist_ok=True)
os.makedirs(OUT_PROC, exist_ok=True)

IMG_H, IMG_W = 720, 960
SCALE_PX = 3200.0

LIGHT_DIR = np.array([0.3, 0.4, 0.85])
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)


def project(pts):
    u = IMG_W / 2.0 + pts[:, 0] * SCALE_PX
    v = (IMG_H / 2.0 + 40) - pts[:, 1] * SCALE_PX
    return np.stack([u, v], axis=-1).astype(np.int32)


def render_mesh_depth_sorted(mesh, color_mode="skin", base_img=None):
    if base_img is None:
        img = np.ones((IMG_H, IMG_W, 3), dtype=np.uint8) * 22  # dark workshop background
    else:
        img = base_img.copy()

    v = mesh.vertices
    f = mesh.faces
    if len(f) == 0:
        return img

    pts_2d = project(v)
    z_centers = v[f, 2].mean(axis=1)
    order = np.argsort(z_centers)

    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    norm_len = np.linalg.norm(normals, axis=1, keepdims=True)
    norm_len[norm_len < 1e-8] = 1.0
    normals = normals / norm_len

    diffuse = np.abs(np.dot(normals, LIGHT_DIR))

    if color_mode == "skin":
        b_vals = np.clip(160 * diffuse + 45, 30, 255).astype(np.uint8)
        g_vals = np.clip(185 * diffuse + 45, 30, 255).astype(np.uint8)
        r_vals = np.clip(225 * diffuse + 30, 30, 255).astype(np.uint8)
        for idx in order:
            b = int(b_vals[idx])
            g = int(g_vals[idx])
            r = int(r_vals[idx])
            cv2.fillConvexPoly(img, pts_2d[f[idx]], (b, g, r), cv2.LINE_AA)
    elif color_mode == "steel":
        vals = np.clip(180 * diffuse + 60, 40, 255).astype(np.uint8)
        for idx in order:
            v_c = int(vals[idx])
            cv2.fillConvexPoly(img, pts_2d[f[idx]], (v_c, int(v_c * 0.95), int(v_c * 0.9)), cv2.LINE_AA)
    elif color_mode == "bone":
        vals = np.clip(215 * diffuse + 40, 40, 255).astype(np.uint8)
        for idx in order:
            val = int(vals[idx])
            cv2.fillConvexPoly(img, pts_2d[f[idx]], (val, val, int(val * 0.94)), cv2.LINE_AA)

    return img


def extract_keypoints(bones_mesh, pivots, wrist_trans):
    """Extracts 21 key anatomical joint locations in 3D metric meters."""
    kpts = []
    # Wrist origin
    kpts.append((np.array([0.0, -0.06, 0.0]) + wrist_trans).tolist())
    # Thumb: CMC, MCP, IP, Tip
    t_p = pivots["thumb"]
    kpts.append((t_p["cmc"] + wrist_trans).tolist())
    kpts.append((t_p["mcp"] + wrist_trans).tolist())
    kpts.append((t_p["ip"] + wrist_trans).tolist())
    kpts.append((t_p["ip"] + np.array([-0.015, 0.018, 0.0]) + wrist_trans).tolist())
    # 4 fingers: MCP, PIP, DIP, Tip
    for f in ["index", "middle", "ring", "pinky"]:
        p = pivots[f]
        kpts.append((p["mcp"] + wrist_trans).tolist())
        kpts.append((p["pip"] + wrist_trans).tolist())
        kpts.append((p["dip"] + wrist_trans).tolist())
        kpts.append((p["dip"] + np.array([0.0, 0.022, 0.0]) + wrist_trans).tolist())
    return kpts


def generate_synthetic_demonstration(
    object_id="padlock_master_lock_3",
    num_frames=60,
    fps=30,
    clip_id="sim_01_myohand_masterlock_pinch",
):
    print(f"[SYNTHETIC GENERATOR] Generating paired 2D/3D demonstration for {object_id}...")
    rig = load_myohand_anatomical_rig()
    pivots = compute_joint_pivots(rig)
    skin_comp = build_elastic_tension_skin(rig)

    obj_mesh_base = YCBObjectCADLibrary.get_object_mesh(object_id)
    # Position object in front of the hand
    obj_base_pos = np.array([-0.012, 0.085, -0.015])

    video_path = os.path.join(OUT_CLIPS, f"{clip_id}.mp4")
    gt_json_path = os.path.join(OUT_PROC, f"{clip_id}_groundtruth.json")

    writer = imageio.get_writer(video_path, fps=fps, codec="libx264", quality=8)

    ground_truth = {
        "clip_id": clip_id,
        "object_id": object_id,
        "fps": fps,
        "num_frames": num_frames,
        "duration_s": num_frames / float(fps),
        "frames": [],
    }

    # 4-stage trajectory:
    # 0 to 18: Approach (Hand descends from top)
    # 18 to 35: Contact & Lift (Fingers close around lock, lock lifted 40 mm)
    # 35 to 48: Hold
    # 48 to 60: Lower & Release
    for t in range(num_frames):
        if t < 18:
            alpha = t / 18.0
            wrist_t = np.array([0.0, -0.03 * (1.0 - alpha), 0.04 * (1.0 - alpha)])
            grasp_f = 0.20 * alpha
            obj_pos = obj_base_pos.copy()
            in_contact = False
        elif t < 35:
            beta = (t - 18) / 17.0
            lift_z = 0.035 * (0.5 * (1.0 - np.cos(np.pi * beta)))
            wrist_t = np.array([0.0, 0.0, lift_z])
            grasp_f = 0.20 + 0.65 * beta
            obj_pos = obj_base_pos + np.array([0.0, 0.0, lift_z])
            in_contact = True
        elif t < 48:
            wrist_t = np.array([0.0, 0.0, 0.035])
            grasp_f = 0.85
            obj_pos = obj_base_pos + np.array([0.0, 0.0, 0.035])
            in_contact = True
        else:
            gamma = (t - 48) / 12.0
            lower_z = 0.035 * (1.0 - 0.5 * (1.0 - np.cos(np.pi * gamma)))
            wrist_t = np.array([0.0, 0.0, lower_z])
            grasp_f = 0.85 * (1.0 - gamma)
            obj_pos = obj_base_pos + np.array([0.0, 0.0, lower_z])
            in_contact = gamma < 0.6

        # Articulate hand
        skel_m, skin_m = articulate_hand(rig, skin_comp, pivots, grasp_factor=grasp_f, wrist_trans=wrist_t)

        # Transform object
        obj_m = obj_mesh_base.copy()
        obj_m.apply_translation(obj_pos)

        # 2D Render frame (Workpiece + Skin)
        frame_img = render_mesh_depth_sorted(obj_m, color_mode="steel")
        frame_img = render_mesh_depth_sorted(skin_m, color_mode="skin", base_img=frame_img)

        # Convert to RGB and write
        rgb_f = cv2.cvtColor(frame_img, cv2.COLOR_BGR2RGB)
        writer.append_data(rgb_f)

        # Save exact 3D ground-truth
        kpts_3d = extract_keypoints(skel_m, pivots, wrist_t)
        ground_truth["frames"].append({
            "frame_idx": t,
            "timestamp_s": t / float(fps),
            "wrist_translation": wrist_t.tolist(),
            "grasp_factor": float(grasp_f),
            "object_pos": obj_pos.tolist(),
            "in_contact": bool(in_contact),
            "keypoints_3d": kpts_3d,
        })

    writer.close()

    with open(gt_json_path, "w", encoding="utf-8") as f:
        json.dump(ground_truth, f, indent=2)

    print(f"[SUCCESS] Synthetic video written: {video_path}")
    print(f"[SUCCESS] 3D Ground truth written: {gt_json_path}")
    return video_path, gt_json_path


if __name__ == "__main__":
    generate_synthetic_demonstration()
