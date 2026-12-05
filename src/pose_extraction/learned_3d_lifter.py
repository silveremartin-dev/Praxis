"""
MoCap-Supervised Monocular 2D-to-3D Hand Lifting Network (`src/pose_extraction/learned_3d_lifter.py`).

Implements the Praxis MoCap-Supervision Flywheel (AGENTS.md Sec 3.3):
- Strictly BLIND at inference time: takes ONLY monocular 2D MediaPipe landmarks + 3D world landmarks
  + camera intrinsics (fx, fy, cx, cy) — ZERO access to MoCap data.
- Supports both:
    1. `MonocularHandLifterNet` (single-frame Residual MLP, backward compatible)
    2. `TemporalHandLifterNet` (7-frame Temporal Residual Conv + Attention network that resolves
       monocular occlusion spikes and Z-depth jitter across neighboring frames)
- Supports canonical chirality mirroring so one trained model lifts BOTH Right Hand (RH) and Left Hand (LH).
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DEFAULT_CHECKPOINT_PATH = os.path.join(REPO_ROOT, "data", "models", "praxis_3d_lifter.pt")

# Kinematic parent-child bone pairs for bone-length consistency loss
BONE_PAIRS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]

PALM_RAYS = [(0, 1), (0, 5), (0, 9), (0, 13), (0, 17)]


def extract_vision_features(
    pts_2d_px: np.ndarray,
    pts_world_m: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    mirror_x: bool = False,
) -> np.ndarray:
    """
    Extracts a 152-dim pure monocular vision feature vector from a single frame:
      - 42 dims: normalized camera rays (u_n, v_n) for all 21 joints
      - 42 dims: wrist-centered rays (u_n - u_n0, v_n - v_n0)
      - 63 dims: wrist-centered MediaPipe 3D world landmarks (meters -> decimeters)
      -  5 dims: apparent 2D palm bone lengths in normalized ray units (strong depth cue!)

    When `mirror_x=True` (used for Left Hand chirality canonicalization), u_n and world_x are negated
    so left hands map onto the exact same canonical right-hand geometry space.
    """
    u_n = (pts_2d_px[:, 0] - cx) / fx
    v_n = (pts_2d_px[:, 1] - cy) / fy
    if mirror_x:
        u_n = -u_n

    rays = np.column_stack([u_n, v_n])  # (21, 2)
    rays_rel = rays - rays[0:1]         # (21, 2)

    w_rel = (pts_world_m - pts_world_m[0:1]) * 10.0  # (21, 3), ~order 1.0
    if mirror_x:
        w_rel = w_rel.copy()
        w_rel[:, 0] = -w_rel[:, 0]

    palm_spans = np.array(
        [np.hypot(u_n[b] - u_n[a], v_n[b] - v_n[a]) for a, b in PALM_RAYS],
        dtype=np.float32,
    )

    feat = np.concatenate([
        rays.reshape(-1),
        rays_rel.reshape(-1),
        w_rel.reshape(-1),
        palm_spans,
    ]).astype(np.float32)
    return feat


def build_temporal_windows(
    feats: np.ndarray,
    window_size: int = 7,
) -> np.ndarray:
    """
    Builds edge-padded temporal windows of shape (T, window_size, F) from a sequence (T, F).
    """
    t_len, f_dim = feats.shape
    half = window_size // 2
    padded = np.pad(feats, ((half, half), (0, 0)), mode="edge")
    windows = np.zeros((t_len, window_size, f_dim), dtype=np.float32)
    for t in range(t_len):
        windows[t] = padded[t : t + window_size]
    return windows


class _ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class MonocularHandLifterNet(nn.Module):
    """
    Lightweight Residual MLP mapping 152 pure monocular vision features -> 21-joint 3D camera coords (mm).
    Uses exact pinhole projection for the wrist anchor + learned residual correction + 20 root-relative offsets.
    """

    def __init__(self, in_dim: int = 152, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.block1 = _ResBlock(hidden_dim, dropout)
        self.block2 = _ResBlock(hidden_dim, dropout)
        self.block3 = _ResBlock(hidden_dim, dropout)

        self.wrist_head = nn.Linear(hidden_dim, 3)
        self.rel_head = nn.Linear(hidden_dim, 20 * 3)

    def forward(self, feat_norm: torch.Tensor, wrist_ray: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(feat_norm)
        h = self.block1(h)
        h = self.block2(h)
        h = self.block3(h)

        w_out = self.wrist_head(h)
        z0 = 900.0 + w_out[:, 2] * 200.0
        x0 = wrist_ray[:, 0] * z0 + w_out[:, 0] * 20.0
        y0 = wrist_ray[:, 1] * z0 + w_out[:, 1] * 20.0
        wrist_3d = torch.stack([x0, y0, z0], dim=-1).unsqueeze(1)

        rel_20 = self.rel_head(h).view(-1, 20, 3) * 100.0
        zeros_root = torch.zeros_like(wrist_3d)
        rel_21 = torch.cat([zeros_root, rel_20], dim=1)
        return wrist_3d + rel_21


class _TemporalConvBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(dim, dim, kernel_size, padding=pad, dilation=dilation)
        self.norm1 = nn.LayerNorm(dim)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size, padding=pad, dilation=dilation)
        self.norm2 = nn.LayerNorm(dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W, D)
        h = self.conv1(x.transpose(1, 2)).transpose(1, 2)
        h = self.drop(self.act(self.norm1(h)))
        h = self.conv2(h.transpose(1, 2)).transpose(1, 2)
        h = self.norm2(h)
        return self.act(x + h)


class TemporalHandLifterNet(nn.Module):
    """
    Multi-frame Temporal 2D-to-3D Hand Lifter (window_size = 7 frames: [t-3 .. t+3]).
    Combines frame-level feature projection, dilated 1D temporal convolutions, and center-frame
    attention fusion to suppress monocular occlusion spikes and Z-depth jitter.
    """

    def __init__(
        self,
        in_dim: int = 152,
        hidden_dim: int = 256,
        window_size: int = 7,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.window_size = window_size
        self.center_idx = window_size // 2

        self.frame_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, window_size, hidden_dim) * 0.02)

        self.tconv1 = _TemporalConvBlock(hidden_dim, kernel_size=3, dilation=1, dropout=dropout)
        self.tconv2 = _TemporalConvBlock(hidden_dim, kernel_size=3, dilation=2, dropout=dropout)

        # Lightweight temporal attention weights across the W frames
        self.attn_score = nn.Linear(hidden_dim, 1)

        # Fuse center frame representation + temporal attention context
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.res_head = _ResBlock(hidden_dim, dropout)

        self.wrist_head = nn.Linear(hidden_dim, 3)
        self.rel_head = nn.Linear(hidden_dim, 20 * 3)

    def forward(self, feat_win_norm: torch.Tensor, wrist_ray: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat_win_norm: (B, W, 152) standardized temporal window of vision features
            wrist_ray: (B, 2) center-frame normalized wrist camera ray [u_n0, v_n0]
        Returns:
            pts_cam_mm: (B, 21, 3) predicted 3D camera-space coordinates in mm
        """
        if feat_win_norm.dim() == 2:
            # Allow single-frame fallback by repeating across window
            feat_win_norm = feat_win_norm.unsqueeze(1).expand(-1, self.window_size, -1)

        h = self.frame_proj(feat_win_norm) + self.pos_emb
        h = self.tconv1(h)
        h = self.tconv2(h)

        # Temporal attention pooling
        w_attn = torch.softmax(self.attn_score(h), dim=1)  # (B, W, 1)
        h_ctx = (h * w_attn).sum(dim=1)                    # (B, D)
        h_ctr = h[:, self.center_idx, :]                   # (B, D)

        h_fused = self.res_head(self.fuse(torch.cat([h_ctr, h_ctx], dim=-1)))

        w_out = self.wrist_head(h_fused)
        z0 = 900.0 + w_out[:, 2] * 200.0
        x0 = wrist_ray[:, 0] * z0 + w_out[:, 0] * 20.0
        y0 = wrist_ray[:, 1] * z0 + w_out[:, 1] * 20.0
        wrist_3d = torch.stack([x0, y0, z0], dim=-1).unsqueeze(1)

        rel_20 = self.rel_head(h_fused).view(-1, 20, 3) * 100.0
        zeros_root = torch.zeros_like(wrist_3d)
        rel_21 = torch.cat([zeros_root, rel_20], dim=1)
        return wrist_3d + rel_21


def compute_hand_loss(pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Differentiable MoCap supervision loss:
      L = MPJPE_abs + 1.5 * MPJPE_rel + 0.5 * BoneLengthError
    """
    abs_mpjpe = torch.linalg.norm(pred - target, dim=-1).mean()
    pred_rel = pred - pred[:, 0:1, :]
    targ_rel = target - target[:, 0:1, :]
    rel_mpjpe = torch.linalg.norm(pred_rel - targ_rel, dim=-1).mean()

    bone_errs = []
    for a, b in BONE_PAIRS:
        l_pred = torch.linalg.norm(pred[:, b, :] - pred[:, a, :], dim=-1)
        l_targ = torch.linalg.norm(target[:, b, :] - target[:, a, :], dim=-1)
        bone_errs.append(torch.abs(l_pred - l_targ).mean())
    bone_loss = torch.stack(bone_errs).mean()

    total = abs_mpjpe + 1.5 * rel_mpjpe + 0.5 * bone_loss
    return total, abs_mpjpe, rel_mpjpe


class LearnedMonocularLifter:
    """
    Unified inference wrapper supporting both single-frame (`MonocularHandLifterNet`)
    and multi-frame temporal (`TemporalHandLifterNet`) checkpoints, with automatic
    left/right chirality mirroring.
    """

    def __init__(self, checkpoint_path: str = DEFAULT_CHECKPOINT_PATH):
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Lifter checkpoint not found: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.mean = ckpt["feat_mean"].astype(np.float32)
        self.std = ckpt["feat_std"].astype(np.float32)
        self.metadata = ckpt.get("metadata", {})
        self.arch = ckpt.get("arch", "single_frame")
        self.window_size = int(ckpt.get("window_size", 1))
        hidden_dim = int(ckpt.get("hidden_dim", 256))

        if self.arch == "temporal":
            self.model = TemporalHandLifterNet(
                in_dim=len(self.mean),
                hidden_dim=hidden_dim,
                window_size=self.window_size,
            )
        else:
            self.model = MonocularHandLifterNet(
                in_dim=len(self.mean),
                hidden_dim=hidden_dim,
            )
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    @torch.no_grad()
    def predict_camera_3d_mm(
        self,
        pts_2d_px: np.ndarray,
        pts_world_m: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        is_left: bool = False,
    ) -> np.ndarray:
        """Single-frame inference (compatible with both single-frame and temporal models)."""
        feat = extract_vision_features(pts_2d_px, pts_world_m, fx, fy, cx, cy, mirror_x=is_left)
        feat_norm = (feat - self.mean) / np.maximum(self.std, 1e-5)
        u_n0 = (pts_2d_px[0, 0] - cx) / fx
        v_n0 = (pts_2d_px[0, 1] - cy) / fy
        if is_left:
            u_n0 = -u_n0
        wrist_ray = np.array([u_n0, v_n0], dtype=np.float32)

        x_t = torch.from_numpy(feat_norm).unsqueeze(0)
        r_t = torch.from_numpy(wrist_ray).unsqueeze(0)
        out = self.model(x_t, r_t)[0].numpy().astype(np.float64)
        if is_left:
            out[:, 0] = -out[:, 0]
        return out

    @torch.no_grad()
    def predict_sequence_camera_3d_mm(
        self,
        pts_2d_seq: np.ndarray,
        pts_world_seq: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        is_left: bool = False,
    ) -> np.ndarray:
        """
        Batched sequence inference over T frames using the full temporal context window.
        Args:
            pts_2d_seq: (T, 21, 2) pixel coordinates
            pts_world_seq: (T, 21, 3) MediaPipe world landmarks in meters
        Returns:
            (T, 21, 3) predicted 3D camera-space coordinates in mm
        """
        t_len = len(pts_2d_seq)
        if t_len == 0:
            return np.zeros((0, 21, 3), dtype=np.float64)

        feats = np.stack(
            [
                extract_vision_features(pts_2d_seq[t], pts_world_seq[t], fx, fy, cx, cy, mirror_x=is_left)
                for t in range(t_len)
            ],
            axis=0,
        )
        feats_norm = (feats - self.mean) / np.maximum(self.std, 1e-5)

        u_n0 = (pts_2d_seq[:, 0, 0] - cx) / fx
        v_n0 = (pts_2d_seq[:, 0, 1] - cy) / fy
        if is_left:
            u_n0 = -u_n0
        wrist_rays = np.column_stack([u_n0, v_n0]).astype(np.float32)

        if self.arch == "temporal":
            wins = build_temporal_windows(feats_norm, window_size=self.window_size)
            x_t = torch.from_numpy(wins)
        else:
            x_t = torch.from_numpy(feats_norm)
        r_t = torch.from_numpy(wrist_rays)

        out = self.model(x_t, r_t).numpy().astype(np.float64)
        if is_left:
            out[:, :, 0] = -out[:, :, 0]
        return out
