import os
import sys
import cv2
import numpy as np
import torch
from yacs.config import CfgNode as CN

sys.path.insert(0, "src/pose_extraction")
import hamer
from hamer.models import HAMER

HAND_BONE_PAIRS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
]

def load_hamer_pipeline():
    with open("models/hamer/model_config.yaml", "r") as f:
        cfg = CN.load_cfg(f)

    cfg.defrost()
    cfg.MANO.DATA_DIR = "models/hamer"
    cfg.MANO.MODEL_PATH = "models/hamer"
    cfg.MANO.MEAN_PARAMS = "models/hamer/mano_mean_params.npz"
    if "PRETRAINED_WEIGHTS" in cfg.MODEL.BACKBONE:
        cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
    cfg.freeze()

    print("Loading HaMeR ViT-Huge 3D model...")
    model = HAMER.load_from_checkpoint(
        "models/hamer/hamer.ckpt", strict=False, cfg=cfg, init_renderer=False
    )
    model.eval()
    return model, cfg

def preprocess_crop(frame, center_x, center_y, box_size, is_left=False):
    """Crops a square region around (center_x, center_y), resizes to 256x256, normalizes."""
    h0, w0 = frame.shape[:2]
    half = box_size / 2.0
    x1 = int(round(center_x - half))
    y1 = int(round(center_y - half))
    x2 = int(round(center_x + half))
    y2 = int(round(center_y + half))

    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - w0)
    pad_bot = max(0, y2 - h0)

    crop = frame[max(0, y1):min(h0, y2), max(0, x1):min(w0, x2)]
    if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bot > 0:
        crop = cv2.copyMakeBorder(crop, pad_top, pad_bot, pad_left, pad_right, cv2.BORDER_CONSTANT, value=[114, 114, 114])

    if is_left:
        crop = cv2.flip(crop, 1)  # Left hand canonical flip

    resized = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (rgb - mean) / std
    tensor = torch.from_numpy(np.transpose(norm, (2, 0, 1))).unsqueeze(0).float()
    return tensor, (x1, y1, box_size, is_left)

def unproject_to_global(j2d_norm, crop_info):
    """Converts 2D keypoints from 256x256 crop space back to 1280x720 video coordinates."""
    x1, y1, box_size, is_left = crop_info
    # j2d_norm is normalized in [-0.5, 0.5] or [0, 256]
    # Perspective projection produces normalized image coordinates in [-0.5, 0.5] * 256
    # Let's verify: j2d is in pixel coords on the 256x256 crop:
    pts = j2d_norm.copy()
    if is_left:
        pts[:, 0] = 256.0 - pts[:, 0]
    # Map from 256x256 to global frame
    global_pts = np.zeros_like(pts)
    global_pts[:, 0] = x1 + (pts[:, 0] / 256.0) * box_size
    global_pts[:, 1] = y1 + (pts[:, 1] / 256.0) * box_size
    return global_pts

def run_hamer_on_frame():
    model, cfg = load_hamer_pipeline()

    video_path = "data/clips/LPL_MasterLock_No3_clip_40s_50s.mp4"
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 264)
    ret, frame = cap.read()
    if not ret:
        print("Failed to read video frame!")
        return

    h0, w0 = frame.shape[:2]
    vis = frame.copy()

    # Right Hand (Pointing at Master Lock)
    # Center around x=820, y=530, box_size=420
    rh_tensor, rh_info = preprocess_crop(frame, 840, 520, 440, is_left=False)

    # Left Hand (Holding lock body)
    # Center around x=440, y=420, box_size=440
    lh_tensor, lh_info = preprocess_crop(frame, 440, 420, 440, is_left=True)

    with torch.no_grad():
        print("Running HaMeR 3D Hand Mesh Recovery forward pass...")
        out_rh = model({"img": rh_tensor})
        out_lh = model({"img": lh_tensor})

    # Right hand joints (21 OpenPose/MANO format)
    rh_j2d = out_rh["pred_keypoints_2d"][0].cpu().numpy()
    # Bring from [-0.5, 0.5]*256 or [0, 256]
    rh_j2d_px = (rh_j2d + 0.5) * 256.0 if rh_j2d.min() < 0 else rh_j2d
    rh_global = unproject_to_global(rh_j2d_px, rh_info)

    # Left hand joints
    lh_j2d = out_lh["pred_keypoints_2d"][0].cpu().numpy()
    lh_j2d_px = (lh_j2d + 0.5) * 256.0 if lh_j2d.min() < 0 else lh_j2d
    lh_global = unproject_to_global(lh_j2d_px, lh_info)

    # Draw on visualization image
    cv2.rectangle(vis, (12, 12), (480, 44), (15, 20, 25), -1)
    cv2.putText(
        vis,
        "Option B: HaMeR (ViT-Huge 3D Hand Mesh Recovery)",
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (52, 211, 153),
        1,
        cv2.LINE_AA,
    )

    # Draw Right Hand (Emerald / Orange)
    for a, b in HAND_BONE_PAIRS:
        p1 = tuple(rh_global[a].astype(int))
        p2 = tuple(rh_global[b].astype(int))
        cv2.line(vis, p1, p2, (129, 185, 16), 4, cv2.LINE_AA)
    for k in range(21):
        p = tuple(rh_global[k].astype(int))
        col = (11, 158, 245) if k in (4, 8, 12, 16, 20) else (153, 211, 52)
        cv2.circle(vis, p, 7 if k in (4, 8, 12, 16, 20, 0) else 5, col, -1, cv2.LINE_AA)
        cv2.circle(vis, p, 7 if k in (4, 8, 12, 16, 20, 0) else 5, (5, 8, 17), 2, cv2.LINE_AA)

    # Draw Left Hand (Cyan / Orange)
    for a, b in HAND_BONE_PAIRS:
        p1 = tuple(lh_global[a].astype(int))
        p2 = tuple(lh_global[b].astype(int))
        cv2.line(vis, p1, p2, (212, 182, 6), 4, cv2.LINE_AA)
    for k in range(21):
        p = tuple(lh_global[k].astype(int))
        col = (11, 158, 245) if k in (4, 8, 12, 16, 20) else (248, 189, 56)
        cv2.circle(vis, p, 7 if k in (4, 8, 12, 16, 20, 0) else 5, col, -1, cv2.LINE_AA)
        cv2.circle(vis, p, 7 if k in (4, 8, 12, 16, 20, 0) else 5, (5, 8, 17), 2, cv2.LINE_AA)

    out_path = r"C:\Users\silve\.gemini\antigravity\brain\5eb7cf8d-a6d8-47a0-ad1d-925676cd6bf3\hamer_mocap_render_07_lpl_masterlock.jpg"
    cv2.imwrite(out_path, vis)
    print("HaMeR 3D MoCap rendering successfully saved to:", out_path)

if __name__ == "__main__":
    run_hamer_on_frame()
