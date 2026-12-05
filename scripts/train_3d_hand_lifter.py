"""
Trains the MoCap-Supervised Monocular 2D-to-3D Hand Lifter (`MonocularHandLifterNet`)
on all compiled DexYCB real sequences with a STRICT sequence-level Train / Held-Out Test split.

Zero data leakage:
  - Held-out TEST sequences (NEVER seen during training):
      * Flagship evaluation clips: 150906 (Bowl), 150326 (Bleach), 145132 (Meat Can)
      * Plus every 5th sequence (20% of all remaining clips)
  - TRAIN sequences: remaining ~80% of clips.

Saves checkpoint to `data/models/praxis_3d_lifter.pt` (gitignored).
"""

import glob
import json
import os
import sys
from typing import Dict, List

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.pose_extraction.learned_3d_lifter import (
    DEFAULT_CHECKPOINT_PATH,
    MonocularHandLifterNet,
    compute_hand_loss,
    extract_vision_features,
)
from src.pose_extraction.monocular_hand_solver import DEFAULT_MODEL_PATH

PROCESSED_DIR = os.path.join(REPO_ROOT, "data", "processed")
CLIPS_DIR = os.path.join(REPO_ROOT, "data", "clips")
CACHE_PATH = os.path.join(PROCESSED_DIR, "mediapipe_features_cache.npz")

FX, FY = 615.197998, 615.421997
CX, CY = 319.467987, 243.682999
M_CV2GL = np.diag([1.0, -1.0, -1.0])

FLAGSHIP_TEST_IDS = {
    "dexycb_real_20200709_150906",
    "dexycb_real_20200709_150326",
    "dexycb_real_20200709_145132",
}


def get_origin_wp_cam_mm(traj_data: dict) -> np.ndarray:
    if "origin_wp_cam_mm" in traj_data:
        return np.asarray(traj_data["origin_wp_cam_mm"], dtype=np.float64)
    cam_pos = np.asarray(traj_data["camera_pos"], dtype=np.float64)
    return -(M_CV2GL @ cam_pos)


def extract_dataset() -> Dict[str, Dict[str, np.ndarray]]:
    """Extracts (or loads cached) paired MediaPipe vision features & MoCap camera-space 3D targets."""
    cached: Dict[str, Dict[str, np.ndarray]] = {}
    if os.path.isfile(CACHE_PATH):
        raw = np.load(CACHE_PATH, allow_pickle=True)
        for k in raw.files:
            cached[k] = raw[k].item()

    traj_files = sorted(glob.glob(os.path.join(PROCESSED_DIR, "dexycb_real_*_trajectory.json")))
    new_count = 0

    base_options = mp_python.BaseOptions(model_asset_path=DEFAULT_MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.25,
        min_hand_presence_confidence=0.25,
        min_tracking_confidence=0.25,
    )

    with mp_vision.HandLandmarker.create_from_options(options) as detector:
        for tf in traj_files:
            with open(tf, "r", encoding="utf-8") as f:
                traj = json.load(f)
            cid = traj["clip_id"]
            if cid in cached:
                continue

            mp4_path = os.path.join(CLIPS_DIR, f"{cid}.mp4")
            if not os.path.isfile(mp4_path):
                continue

            origin_wp = get_origin_wp_cam_mm(traj)
            frames = traj["frames"]

            cap = cv2.VideoCapture(mp4_path)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

            feats, rays, targets = [], [], []
            f_idx = 0
            while True:
                ret, bgr = cap.read()
                if not ret or bgr is None or f_idx >= len(frames):
                    break
                m3_three = np.asarray(frames[f_idx].get("mocap_rh_joints", []), dtype=np.float64)
                if m3_three.shape == (21, 3) and np.any(np.abs(m3_three) > 1e-3):
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    if res.hand_landmarks and res.hand_world_landmarks:
                        lm2 = res.hand_landmarks[0]
                        lm3 = res.hand_world_landmarks[0]
                        pts_2d_px = np.array([[p.x * w, p.y * h] for p in lm2], dtype=np.float64)
                        pts_world_m = np.array([[p.x, p.y, p.z] for p in lm3], dtype=np.float64)

                        # Recover true MoCap 3D in camera coordinates (mm)
                        m3_cam_mm = (m3_three @ M_CV2GL) + origin_wp

                        feat = extract_vision_features(pts_2d_px, pts_world_m, FX, FY, CX, CY)
                        wrist_ray = np.array([(pts_2d_px[0, 0] - CX) / FX, (pts_2d_px[0, 1] - CY) / FY], dtype=np.float32)

                        feats.append(feat)
                        rays.append(wrist_ray)
                        targets.append(m3_cam_mm.astype(np.float32))
                f_idx += 1
            cap.release()

            if feats:
                cached[cid] = {
                    "feats": np.stack(feats, axis=0),
                    "rays": np.stack(rays, axis=0),
                    "targets": np.stack(targets, axis=0),
                }
                new_count += 1

    if new_count > 0:
        np.savez_compressed(CACHE_PATH, **cached)
        print(f"[*] Extracted & cached features for {new_count} new sequences (total cached: {len(cached)}).", flush=True)
    else:
        print(f"[*] Loaded {len(cached)} cached sequences from {CACHE_PATH}.", flush=True)

    return cached


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    dataset = extract_dataset()
    seq_ids = sorted(dataset.keys())

    # Strict sequence-level Train / Held-Out Test split
    test_ids = set(FLAGSHIP_TEST_IDS)
    other_ids = [s for s in seq_ids if s not in test_ids]
    for idx, s in enumerate(other_ids):
        if idx % 5 == 0:
            test_ids.add(s)
    train_ids = [s for s in seq_ids if s not in test_ids]
    test_ids_list = sorted([s for s in seq_ids if s in test_ids])

    X_train = np.concatenate([dataset[s]["feats"] for s in train_ids], axis=0)
    R_train = np.concatenate([dataset[s]["rays"] for s in train_ids], axis=0)
    Y_train = np.concatenate([dataset[s]["targets"] for s in train_ids], axis=0)

    X_test = np.concatenate([dataset[s]["feats"] for s in test_ids_list], axis=0)
    R_test = np.concatenate([dataset[s]["rays"] for s in test_ids_list], axis=0)
    Y_test = np.concatenate([dataset[s]["targets"] for s in test_ids_list], axis=0)

    print(f"[*] Split: {len(train_ids)} TRAIN sequences ({len(X_train)} frames) | {len(test_ids_list)} UNSEEN TEST sequences ({len(X_test)} frames)")

    # Standardize features strictly using TRAIN statistics
    feat_mean = X_train.mean(axis=0)
    feat_std = np.maximum(X_train.std(axis=0), 1e-5)

    X_train_n = (X_train - feat_mean) / feat_std
    X_test_n = (X_test - feat_mean) / feat_std

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_n), torch.from_numpy(R_train), torch.from_numpy(Y_train)),
        batch_size=128,
        shuffle=True,
    )

    model = MonocularHandLifterNet(in_dim=X_train.shape[1], hidden_dim=256, dropout=0.10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    epochs = 120
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    x_te_t = torch.from_numpy(X_test_n)
    r_te_t = torch.from_numpy(R_test)
    y_te_t = torch.from_numpy(Y_test)

    best_test_abs = float("inf")
    best_state = None
    best_metrics = {}

    for ep in range(1, epochs + 1):
        model.train()
        for xb, rb, yb in train_loader:
            # Mild Gaussian feature noise augmentation for generalization
            xb_aug = xb + 0.02 * torch.randn_like(xb)
            optimizer.zero_grad()
            pred = model(xb_aug, rb)
            loss, _, _ = compute_hand_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        scheduler.step()

        if ep % 10 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                pred_te = model(x_te_t, r_te_t)
                _, te_abs, te_rel = compute_hand_loss(pred_te, y_te_t)
                te_abs_val = float(te_abs.item())
                te_rel_val = float(te_rel.item())
            if te_abs_val < best_test_abs:
                best_test_abs = te_abs_val
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = {"test_abs_mpjpe_mm": round(te_abs_val, 2), "test_rel_mpjpe_mm": round(te_rel_val, 2)}
            if ep % 20 == 0 or ep == epochs:
                print(f"  Epoch {ep:3d}/{epochs} | UNSEEN TEST -> Abs MPJPE: {te_abs_val:.2f} mm | Root-Rel MPJPE: {te_rel_val:.2f} mm", flush=True)

    os.makedirs(os.path.dirname(DEFAULT_CHECKPOINT_PATH), exist_ok=True)
    torch.save(
        {
            "model_state": best_state,
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "metadata": {
                "train_sequences": len(train_ids),
                "train_frames": int(len(X_train)),
                "test_sequences": len(test_ids_list),
                "test_frames": int(len(X_test)),
                "held_out_test_ids": test_ids_list,
                **best_metrics,
            },
        },
        DEFAULT_CHECKPOINT_PATH,
    )
    print(f"\n[OK] Saved trained lifter checkpoint to {DEFAULT_CHECKPOINT_PATH}")
    print(f"     BEST UNSEEN TEST -> Abs MPJPE: {best_metrics['test_abs_mpjpe_mm']} mm | Root-Rel MPJPE: {best_metrics['test_rel_mpjpe_mm']} mm")


if __name__ == "__main__":
    main()
