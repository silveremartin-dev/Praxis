"""
Unified Multi-Dataset 3D Hand-Object MoCap Adapters (`src/ingestion/mocap_dataset_adapters.py`).

Standardizes four certified 3D MoCap benchmarks into Praxis's canonical 21-joint
hand convention (millimeters, OpenCV camera frame: +X right, +Y down, +Z forward)
for multi-dataset training and zero-leakage evaluation of `TemporalHandLifterNet`
and `MonocularHandSolver`:
  1. DexYCB (Chao et al., CVPR 2021) — 8-camera RealSense, 20 YCB objects
  2. HO3D-v3 (Hampali et al., CVPR 2020/2022) — OpenGL->OpenCV flip + joint reorder
  3. OakInk (Yang et al., CVPR 2022) — affordance-annotated hand-object grasps
  4. ARCTIC (Fan et al., CVPR 2023) — bimanual LH+RH + articulated 2-part objects
"""

from __future__ import annotations

import glob
import json
import os
import pickle
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# Canonical HO3D / MANO joint order -> MediaPipe 21-joint order
# MediaPipe: 0=Wrist, 1-4=Thumb, 5-8=Index, 9-12=Middle, 13-16=Ring, 17-20=Pinky
HO3D_TO_MEDIAPIPE_IDX: Tuple[int, ...] = (
    0,
    13, 14, 15, 16,  # Thumb (CMC, MCP, IP, TIP)
    1, 2, 3, 17,     # Index
    4, 5, 6, 18,     # Middle
    10, 11, 12, 19,  # Ring
    7, 8, 9, 20,     # Pinky
)

# Standard MANO-21 (DexYCB / OakInk / ARCTIC) is already aligned with MediaPipe-21
MANO21_TO_MEDIAPIPE_IDX: Tuple[int, ...] = tuple(range(21))

# OpenGL (+Y up, -Z forward) <-> OpenCV (+Y down, +Z forward)
M_OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0])


@dataclass
class MoCapFrameSample:
    dataset: str
    sequence_id: str
    frame_idx: int
    fx: float
    fy: float
    cx: float
    cy: float
    img_w: int
    img_h: int
    rh_joints_3d_mm: Optional[np.ndarray] = None  # (21, 3) in OpenCV cam mm
    lh_joints_3d_mm: Optional[np.ndarray] = None  # (21, 3) in OpenCV cam mm
    object_name: str = "Unknown"
    object_pose_4x4: Optional[np.ndarray] = None
    articulation_angle_rad: Optional[float] = None
    metadata: Dict = field(default_factory=dict)

    def project_joints_2d(self, joints_3d_mm: np.ndarray) -> np.ndarray:
        """Projects (21, 3) camera-frame mm joints to normalized [0, 1] image (u, v)."""
        pts = np.asarray(joints_3d_mm, dtype=np.float64)
        z = np.maximum(pts[:, 2], 1.0)
        u = (self.fx * (pts[:, 0] / z) + self.cx) / float(max(self.img_w, 1))
        v = (self.fy * (pts[:, 1] / z) + self.cy) / float(max(self.img_h, 1))
        return np.stack([u, v], axis=-1)


def reorder_joints_to_mediapipe(joints_21: np.ndarray, mapping: Tuple[int, ...]) -> np.ndarray:
    arr = np.asarray(joints_21, dtype=np.float64)
    if arr.shape != (21, 3):
        raise ValueError(f"Expected (21, 3) joints, got {arr.shape}")
    return arr[list(mapping)].copy()


def normalize_ho3d_sample(
    meta: Dict,
    sequence_id: str,
    frame_idx: int,
    img_w: int = 640,
    img_h: int = 480,
) -> Optional[MoCapFrameSample]:
    """Converts a single HO3D-v3 annotation dict (OpenGL meters) to Praxis OpenCV mm."""
    j3d = meta.get("handJoints3D")
    cam_mat = meta.get("camMat")
    if j3d is None or cam_mat is None:
        return None
    j3d_arr = np.asarray(j3d, dtype=np.float64)
    if j3d_arr.shape != (21, 3):
        return None
    # HO3D stores 3D joints in OpenGL camera meters -> convert to OpenCV mm
    j3d_cv_mm = (j3d_arr @ M_OPENGL_TO_OPENCV.T) * 1000.0
    j3d_mp = reorder_joints_to_mediapipe(j3d_cv_mm, HO3D_TO_MEDIAPIPE_IDX)
    K = np.asarray(cam_mat, dtype=np.float64).reshape(3, 3)
    return MoCapFrameSample(
        dataset="ho3d_v3",
        sequence_id=sequence_id,
        frame_idx=frame_idx,
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
        img_w=img_w,
        img_h=img_h,
        rh_joints_3d_mm=j3d_mp,
        object_name=str(meta.get("objName", "YCB Object")),
        metadata={"source_convention": "ho3d_opengl_m"},
    )


def normalize_oakink_sample(
    anno: Dict,
    sequence_id: str,
    frame_idx: int,
    img_w: int = 848,
    img_h: int = 480,
) -> Optional[MoCapFrameSample]:
    """Converts an OakInk-Image / OakInk-Shape annotation dict to Praxis OpenCV mm."""
    j3d = anno.get("hand_j") if "hand_j" in anno else anno.get("joints_3d")
    cam_intr = anno.get("cam_intr") if "cam_intr" in anno else anno.get("K")
    if j3d is None or cam_intr is None:
        return None
    j3d_arr = np.asarray(j3d, dtype=np.float64)
    if j3d_arr.shape != (21, 3):
        return None
    # Auto-detect meters vs millimeters
    scale = 1000.0 if float(np.max(np.abs(j3d_arr))) < 5.0 else 1.0
    j3d_mm = reorder_joints_to_mediapipe(j3d_arr * scale, MANO21_TO_MEDIAPIPE_IDX)
    K = np.asarray(cam_intr, dtype=np.float64).reshape(3, 3)
    obj_tf = anno.get("obj_transf")
    return MoCapFrameSample(
        dataset="oakink",
        sequence_id=sequence_id,
        frame_idx=frame_idx,
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
        img_w=img_w,
        img_h=img_h,
        rh_joints_3d_mm=j3d_mm,
        object_name=str(anno.get("obj_name", anno.get("cate_id", "OakInk Object"))),
        object_pose_4x4=np.asarray(obj_tf, dtype=np.float64).reshape(4, 4) if obj_tf is not None else None,
        metadata={"intent": anno.get("intent", "use")},
    )


def normalize_arctic_sample(
    anno: Dict,
    sequence_id: str,
    frame_idx: int,
    img_w: int = 1000,
    img_h: int = 1000,
) -> Optional[MoCapFrameSample]:
    """Converts an ARCTIC bimanual + articulated-object annotation dict to Praxis OpenCV mm."""
    rh = anno.get("joints_3d_r") if "joints_3d_r" in anno else anno.get("rh_joints_3d")
    lh = anno.get("joints_3d_l") if "joints_3d_l" in anno else anno.get("lh_joints_3d")
    cam_intr = anno.get("K_ego") if "K_ego" in anno else anno.get("K")
    if (rh is None and lh is None) or cam_intr is None:
        return None
    K = np.asarray(cam_intr, dtype=np.float64).reshape(3, 3)

    def _norm_hand(h_raw) -> Optional[np.ndarray]:
        if h_raw is None:
            return None
        arr = np.asarray(h_raw, dtype=np.float64)
        if arr.shape != (21, 3):
            return None
        scale = 1000.0 if float(np.max(np.abs(arr))) < 5.0 else 1.0
        return reorder_joints_to_mediapipe(arr * scale, MANO21_TO_MEDIAPIPE_IDX)

    return MoCapFrameSample(
        dataset="arctic",
        sequence_id=sequence_id,
        frame_idx=frame_idx,
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
        img_w=img_w,
        img_h=img_h,
        rh_joints_3d_mm=_norm_hand(rh),
        lh_joints_3d_mm=_norm_hand(lh),
        object_name=str(anno.get("obj_name", "Articulated Object")),
        articulation_angle_rad=float(anno["obj_arti"]) if "obj_arti" in anno else None,
        metadata={"bimanual": bool(rh is not None and lh is not None)},
    )


# Reference camera profiles & canonical specs for the 4 MoCap benchmarks
MOCAP_DATASET_REGISTRY: Dict[str, Dict] = {
    "dexycb": {
        "name": "DexYCB (8-cam RealSense)",
        "bimanual": False,
        "articulated_objects": False,
        "default_intrinsics": {"fx": 615.2, "fy": 615.4, "cx": 319.5, "cy": 243.7, "w": 640, "h": 480},
        "raw_subdir": "dexycb",
        "url": "https://dex-ycb.github.io/",
    },
    "ho3d_v3": {
        "name": "HO3D-v3 (Hand-Object 3D v3)",
        "bimanual": False,
        "articulated_objects": False,
        "default_intrinsics": {"fx": 614.6, "fy": 614.1, "cx": 320.2, "cy": 244.8, "w": 640, "h": 480},
        "raw_subdir": "ho3d_v3",
        "url": "https://www.tugraz.at/index.php?id=40231",
    },
    "oakink": {
        "name": "OakInk (Affordance Hand-Object)",
        "bimanual": False,
        "articulated_objects": False,
        "default_intrinsics": {"fx": 608.5, "fy": 608.2, "cx": 424.0, "cy": 240.0, "w": 848, "h": 480},
        "raw_subdir": "oakink",
        "url": "https://oakink.net/",
    },
    "arctic": {
        "name": "ARCTIC (Bimanual Articulated)",
        "bimanual": True,
        "articulated_objects": True,
        "default_intrinsics": {"fx": 750.0, "fy": 750.0, "cx": 500.0, "cy": 500.0, "w": 1000, "h": 1000},
        "raw_subdir": "arctic",
        "url": "https://arctic.is.tue.mpg.de/",
    },
}


def discover_installed_mocap_datasets(benchmarks_raw_dir: str, processed_dir: str = "") -> Dict[str, Dict]:
    """Scans local disk to report which of the 4 MoCap datasets are installed vs ready to ingest."""
    status: Dict[str, Dict] = {}
    for key, spec in MOCAP_DATASET_REGISTRY.items():
        if key == "dexycb":
            raw_hits = glob.glob(os.path.join(benchmarks_raw_dir, "dexycb_real_*"))
            proc_hits = glob.glob(os.path.join(processed_dir, "dexycb_real_*_trajectory.json")) if processed_dir else []
            n_seq = max(len(raw_hits), len(proc_hits))
        else:
            sub = os.path.join(benchmarks_raw_dir, spec["raw_subdir"])
            n_seq = len(glob.glob(os.path.join(sub, "*"))) if os.path.isdir(sub) else 0
        status[key] = {
            "name": spec["name"],
            "installed": n_seq > 0,
            "local_sequences": n_seq,
            "bimanual": spec["bimanual"],
            "articulated_objects": spec["articulated_objects"],
            "adapter_ready": True,
            "source_url": spec["url"],
        }
    return status
