"""
Action Chunking Imitation Policy for LeRobot Datasets (`src/policy/action_chunking_policy.py`).

Trains directly on Praxis's exported Hugging Face LeRobot Apache Parquet tables
(`observation.state` [70D: 63D hand joints + 7D object 6-DoF pose] -> `action` [63D hand target])
using residual action-chunk prediction (chunk horizon H=8 steps, inspired by ALOHA ACT)
for smooth, drift-resistant closed-loop robot manipulation rollouts.
"""

import os
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DEFAULT_POLICY_CKPT = os.path.join(REPO_ROOT, "data", "models", "praxis_act_policy.pt")


class _PolicyResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.05):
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


class PraxisActionChunkingPolicy(nn.Module):
    """
    Lightweight Action-Chunking Residual Policy predicting H future delta-hand actions (mm)
    conditioned on the current 70-dim robot/hand + object 6-DoF state.
    """

    def __init__(
        self,
        state_dim: int = 70,
        action_dim: int = 63,
        chunk_size: int = 8,
        hidden_dim: int = 256,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.hidden_dim = hidden_dim

        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.b1 = _PolicyResBlock(hidden_dim, dropout)
        self.b2 = _PolicyResBlock(hidden_dim, dropout)
        self.b3 = _PolicyResBlock(hidden_dim, dropout)
        self.head = nn.Linear(hidden_dim, chunk_size * action_dim)

    def forward(self, state_norm: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state_norm: (B, 70) standardized observation state
        Returns:
            delta_chunk: (B, H, 63) predicted residual joint displacements in mm relative to current hand state
        """
        h = self.encoder(state_norm)
        h = self.b1(h)
        h = self.b2(h)
        h = self.b3(h)
        return self.head(h).view(-1, self.chunk_size, self.action_dim)


def build_object_centric_state(
    hand_21x3: np.ndarray,
    wp_7d: np.ndarray,
    progress_01: float,
) -> np.ndarray:
    """
    Constructs a 70-dim camera-invariant, object-centric observation vector:
      - 63 dims: hand joints relative to workpiece centroid `(hand - wp_pos)` (mm)
      -  4 dims: workpiece orientation quaternion `[qx, qy, qz, qw]`
      -  1 dim : wrist-to-object Euclidean distance (mm)
      -  1 dim : thumb-index pinch aperture (mm)
      -  1 dim : normalized episode phase progress `t / T` in `[0, 1]`
    """
    wp_pos = wp_7d[:3]
    wp_quat = wp_7d[3:7]
    hand_rel = (hand_21x3 - wp_pos[None, :]).reshape(-1)
    wrist_dist = float(np.linalg.norm(hand_21x3[0] - wp_pos))
    aperture = float(np.linalg.norm(hand_21x3[4] - hand_21x3[8]))
    return np.concatenate([
        hand_rel,
        wp_quat,
        [wrist_dist, aperture, float(progress_01)],
    ]).astype(np.float32)


def rollout_closed_loop_episode(
    model: PraxisActionChunkingPolicy,
    state_mean: np.ndarray,
    state_std: np.ndarray,
    gt_hand_seq: np.ndarray,
    gt_wp_seq: np.ndarray,
    replan_every: int = 2,
) -> Tuple[np.ndarray, Dict]:
    """
    Autonomously rolls out the trained object-centric policy in closed loop over an unseen test episode
    using ALOHA-style Temporal Ensembling:
    starting ONLY from frame 0 (`gt_hand_seq[0]`), the policy feeds its OWN predicted hand state
    back as input at every step and blends overlapping H-step action chunks smoothly.
    """
    t_len = len(gt_hand_seq)
    h_chunk = model.chunk_size
    pred_seq = np.zeros((t_len, 21, 3), dtype=np.float64)
    pred_seq[0] = gt_hand_seq[0].copy()

    # Temporal ensembling accumulators for each future timestep
    ens_sum = np.zeros((t_len, 21, 3), dtype=np.float64)
    ens_w = np.zeros((t_len,), dtype=np.float64)
    cur_hand = gt_hand_seq[0].copy()

    model.eval()
    with torch.no_grad():
        for t in range(t_len - 1):
            if t % replan_every == 0:
                prog = t / float(max(t_len - 1, 1))
                obs = build_object_centric_state(cur_hand, gt_wp_seq[t], prog)
                obs_n = (obs - state_mean) / np.maximum(state_std, 1e-5)
                deltas = model(torch.from_numpy(obs_n).unsqueeze(0))[0].numpy().reshape(h_chunk, 21, 3)

                for k in range(h_chunk):
                    tgt_t = t + 1 + k
                    if tgt_t >= t_len:
                        break
                    w_k = float(np.exp(-0.15 * k))
                    ens_sum[tgt_t] += w_k * (cur_hand + deltas[k])
                    ens_w[tgt_t] += w_k

            if ens_w[t + 1] > 0.0:
                cur_hand = ens_sum[t + 1] / ens_w[t + 1]
            pred_seq[t + 1] = cur_hand

    # Metrics against unseen ground-truth trajectory
    joint_errs = np.linalg.norm(pred_seq - gt_hand_seq, axis=-1)  # (T, 21)
    mean_mpjpe = float(joint_errs.mean())
    final_mpjpe = float(joint_errs[-1].mean())

    # Grasp aperture match at final frame (thumb tip 4 to index tip 8)
    gt_ap = float(np.linalg.norm(gt_hand_seq[-1, 4] - gt_hand_seq[-1, 8]))
    pr_ap = float(np.linalg.norm(pred_seq[-1, 4] - pred_seq[-1, 8]))
    aperture_err = abs(pr_ap - gt_ap)

    # Wrist reach success: final predicted wrist within 50 mm of target grasp pose & no blowup
    final_wrist_err = float(np.linalg.norm(pred_seq[-1, 0] - gt_hand_seq[-1, 0]))
    max_step_vel = float(np.max(np.linalg.norm(np.diff(pred_seq[:, 0, :], axis=0), axis=-1))) if t_len > 1 else 0.0
    stable = bool(np.isfinite(pred_seq).all() and max_step_vel < 80.0)
    reach_success = bool(stable and final_wrist_err <= 50.0)

    return pred_seq, {
        "closed_loop_mpjpe_mm": round(mean_mpjpe, 2),
        "final_pose_mpjpe_mm": round(final_mpjpe, 2),
        "final_wrist_err_mm": round(final_wrist_err, 2),
        "grasp_aperture_err_mm": round(aperture_err, 2),
        "max_step_mm": round(max_step_vel, 2),
        "stable": stable,
        "reach_success": reach_success,
    }
