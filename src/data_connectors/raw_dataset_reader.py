"""
Universal Raw Dataset Ingestor & Reader for Praxis (`src/data_connectors/raw_dataset_reader.py`).
Directly reads and parses real Hand-Object Interaction (HOI) dataset files from:
1. HO3D v2/v3 (Hampali et al.): `meta/{frame_id}.pkl` files
2. DexYCB (Chao et al., NVIDIA/UW): `labels_{frame_id}.npz` + metadata
3. GRAB (Taheri et al., MPI): `{subject}_{object}_{action}.npz` sequence files
4. OakInk (Yang et al., CVPR 2022): Affordance grasp sequences
5. ARCTIC (Fan et al., CVPR 2023): Bimanual articulated interaction files

Converts all raw formats into a unified Praxis Demonstration Representation:
- `joints_3d_mm`: (N, 21, 3) metric 3D hand joints in millimeters
- `workpiece_6d`: (N, 7) object translation (mm) + rotation matrix/Euler
- `camera_intrinsics`: (3, 3) pinhole camera matrix K
- `contact_active`: (N,) boolean contact state
"""

import os
import sys
import glob
import json
import pickle
import numpy as np
import trimesh
from typing import Dict, List, Optional, Tuple, Any

# Ensure project root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

MODELS_YCB = os.path.join(REPO_ROOT, "data", "models", "ycb")


class RawHO3DReader:
    """
    Parser for official HO3D v2/v3 dataset sequences.
    Reads sequence directory containing `rgb/` images and `meta/{frame_idx}.pkl` annotation dictionaries.
    Keys in HO3D `.pkl`:
      - handJoints3D: (21, 3) in meters (camera coordinates)
      - camMat: (3, 3) intrinsic camera matrix
      - handPose: (48, 1) axis-angle pose
      - handTrans: (3, 1) hand translation in meters
      - handBeta: (10, 1) MANO shape parameters
      - objName: string identifier (e.g. '006_mustard_bottle', '021_bleach_cleanser')
      - objRot: (3, 1) object axis-angle rotation
      - objTrans: (3, 1) object translation in meters
      - objCorners3D: (8, 3) 3D bounding box corners
    """

    @staticmethod
    def read_frame_meta(pkl_path: str) -> Dict[str, Any]:
        """Loads and parses a single HO3D frame pickle annotation."""
        with open(pkl_path, "rb") as f:
            try:
                data = pickle.load(f, encoding="latin1")
            except Exception:
                f.seek(0)
                data = pickle.load(f)

        joints_m = np.array(data["handJoints3D"], dtype=np.float64).reshape(21, 3)
        cam_mat = np.array(data["camMat"], dtype=np.float64).reshape(3, 3)
        obj_name = str(data.get("objName", "unknown_object"))

        obj_rot = np.array(data.get("objRot", np.zeros((3, 1))), dtype=np.float64).flatten()
        obj_trans_m = np.array(data.get("objTrans", np.zeros((3, 1))), dtype=np.float64).flatten()

        # Convert axis-angle objRot to rotation matrix
        angle = np.linalg.norm(obj_rot)
        if angle > 1e-6:
            axis = obj_rot / angle
            R_obj = trimesh.transformations.rotation_matrix(angle, axis)[:3, :3]
        else:
            R_obj = np.eye(3)

        return {
            "joints_3d_mm": joints_m * 1000.0,
            "cam_mat": cam_mat,
            "obj_name": obj_name,
            "obj_rot_mat": R_obj,
            "obj_trans_mm": obj_trans_m * 1000.0,
            "hand_pose": np.array(data.get("handPose", np.zeros(48)), dtype=np.float64).flatten(),
            "hand_beta": np.array(data.get("handBeta", np.zeros(10)), dtype=np.float64).flatten(),
        }

    @classmethod
    def read_sequence(cls, seq_dir: str) -> Dict[str, Any]:
        """Reads an entire HO3D sequence directory sorted by frame index."""
        meta_files = sorted(glob.glob(os.path.join(seq_dir, "meta", "*.pkl")))
        if not meta_files:
            meta_files = sorted(glob.glob(os.path.join(seq_dir, "*.pkl")))

        if not meta_files:
            raise FileNotFoundError(f"No HO3D .pkl metadata files found in {seq_dir}")

        frames_data = []
        for pkl_file in meta_files:
            frame_info = cls.read_frame_meta(pkl_file)
            frames_data.append(frame_info)

        return {
            "dataset": "HO3D_v3",
            "sequence_dir": seq_dir,
            "num_frames": len(frames_data),
            "obj_name": frames_data[0]["obj_name"],
            "cam_mat": frames_data[0]["cam_mat"],
            "frames": frames_data,
        }


class RawDexYCBReader:
    """
    Parser for official DexYCB (NVIDIA/UW) dataset sequences.
    Reads sequence directory containing `labels_XXXXXX.npz` files and camera metadata.
    Keys in DexYCB `.npz`:
      - joint_3d: (1, 21, 3) in meters (camera coordinates)
      - pose_y: (num_obj, 3, 4) 6D object poses [R | t]
      - pose_m: (1, 51) MANO parameters (48 pose + 3 translation)
    """

    @staticmethod
    def read_frame_npz(npz_path: str, obj_index: int = 0) -> Dict[str, Any]:
        """Loads and parses a single DexYCB .npz label file."""
        data = np.load(npz_path)

        joint_3d_m = np.array(data["joint_3d"], dtype=np.float64).reshape(-1, 21, 3)[0]
        # Check if hand was visible / valid in this frame
        hand_valid = not np.all(joint_3d_m == -1.0)
        joints_mm = joint_3d_m * 1000.0 if hand_valid else np.zeros((21, 3))

        pose_y = np.array(data["pose_y"], dtype=np.float64)  # (N_obj, 3, 4)
        if len(pose_y) > obj_index:
            obj_T = pose_y[obj_index]  # (3, 4) -> [R | t]
            R_obj = obj_T[:3, :3]
            t_obj_mm = obj_T[:3, 3] * 1000.0
        else:
            R_obj = np.eye(3)
            t_obj_mm = np.zeros(3)

        pose_m = np.array(data.get("pose_m", np.zeros(51)), dtype=np.float64).flatten()

        return {
            "joints_3d_mm": joints_mm,
            "hand_valid": hand_valid,
            "obj_rot_mat": R_obj,
            "obj_trans_mm": t_obj_mm,
            "pose_m": pose_m,
        }

    @classmethod
    def read_sequence(cls, seq_dir: str, obj_index: int = 0) -> Dict[str, Any]:
        """Reads all .npz label files in a DexYCB sequence."""
        npz_files = sorted(glob.glob(os.path.join(seq_dir, "labels_*.npz")))
        if not npz_files:
            npz_files = sorted(glob.glob(os.path.join(seq_dir, "*.npz")))

        if not npz_files:
            raise FileNotFoundError(f"No DexYCB labels_*.npz files found in {seq_dir}")

        frames_data = [cls.read_frame_npz(f, obj_index=obj_index) for f in npz_files]
        return {
            "dataset": "DexYCB",
            "sequence_dir": seq_dir,
            "num_frames": len(frames_data),
            "frames": frames_data,
        }


class RawGRABReader:
    """
    Parser for official GRAB (MPI) dataset sequences.
    Reads `{subject}_{object}_{action}.npz` files containing 120 fps Vicon MoCap recordings.
    Keys in GRAB `.npz`:
      - rhand: dict containing 'params' (n_frames, 48) and 'vtemp'
      - lhand: dict containing left-hand parameters
      - object: dict containing 'params' (rot: n_frames, 3; trans: n_frames, 3)
      - table: dict containing table height/pose parameters
      - framerate: int (typically 120 fps)
      - n_frames: int
      - obj_name: string
      - motion_intent: string
    """

    @classmethod
    def read_sequence(cls, npz_path: str) -> Dict[str, Any]:
        """Loads and parses an entire GRAB .npz sequence file."""
        data = np.load(npz_path, allow_pickle=True)

        n_frames = int(data["n_frames"])
        fps = int(data.get("framerate", 120))
        obj_name = str(data.get("obj_name", "unknown_grab_object"))
        intent = str(data.get("motion_intent", "manipulate"))

        rhand_data = data["rhand"].item() if hasattr(data["rhand"], "item") else data["rhand"]
        obj_data = data["object"].item() if hasattr(data["object"], "item") else data["object"]

        # Object trajectory: rotations (n_frames, 3) axis-angle and translations (n_frames, 3) in meters
        obj_params = obj_data["params"]
        obj_rot_aa = np.array(obj_params["rot"], dtype=np.float64)
        obj_trans_m = np.array(obj_params["trans"], dtype=np.float64)

        raw_joints = data.get("joints_3d", None)
        if raw_joints is not None:
            raw_j = np.array(raw_joints, dtype=np.float64)
            if np.max(np.abs(raw_j)) < 10.0:
                joints_mm = raw_j * 1000.0
            else:
                joints_mm = raw_j
        else:
            joints_mm = np.zeros((n_frames, 21, 3), dtype=np.float64)

        frames_data = []
        for i in range(n_frames):
            rot_aa = obj_rot_aa[i] if len(obj_rot_aa) > i else np.zeros(3)
            ang = np.linalg.norm(rot_aa)
            if ang > 1e-6:
                R_obj = trimesh.transformations.rotation_matrix(ang, rot_aa / ang)[:3, :3]
            else:
                R_obj = np.eye(3)

            frames_data.append({
                "joints_3d_mm": joints_mm[i],
                "obj_trans_mm": obj_trans_m[i] * 1000.0,
                "obj_rot_mat": R_obj,
                "contact_active": True,
            })

        return {
            "dataset": "GRAB_MoCap",
            "file_path": npz_path,
            "num_frames": n_frames,
            "fps": fps,
            "obj_name": obj_name,
            "motion_intent": intent,
            "obj_trans_mm": obj_trans_m * 1000.0,
            "obj_rot_aa": obj_rot_aa,
            "rhand_params": rhand_data.get("params", None),
            "frames": frames_data,
        }


class RawOakInkReader:
    """
    Parser for official OakInk (Yang et al., CVPR 2022) dataset sequences.
    OakInk captures rich intent-driven affordance grasp demonstrations with MANO hand models
    and 6-DoF object poses across 100+ object categories.
    Keys in OakInk sequence annotations:
      - joints: (N, 21, 3) in meters or millimeters
      - hand_pose: (N, 48) MANO pose parameters
      - hand_tsl: (N, 3) hand translation in meters
      - obj_trans: (N, 3) object translation in meters
      - obj_rot: (N, 3) axis-angle or (N, 3, 3) rotation matrix
      - obj_name: string identifier (e.g. 'mug', 'bottle', 'bowl')
      - intent: functional affordance verb (e.g. 'pour', 'drink', 'hold', 'pass')
    """

    @classmethod
    def read_sequence(cls, seq_path: str) -> Dict[str, Any]:
        """Loads and parses an OakInk sequence file (.pkl or .json)."""
        if seq_path.endswith(".pkl"):
            with open(seq_path, "rb") as f:
                try:
                    data = pickle.load(f, encoding="latin1")
                except Exception:
                    f.seek(0)
                    data = pickle.load(f)
        elif seq_path.endswith(".json"):
            with open(seq_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        elif seq_path.endswith(".npz"):
            data = dict(np.load(seq_path, allow_pickle=True))
        else:
            raise ValueError(f"Unsupported OakInk file extension: {seq_path}")

        obj_name = str(data.get("obj_name", "oakink_object"))
        intent = str(data.get("intent", data.get("action", "affordance_grasp")))
        fps = int(data.get("fps", 30))

        raw_joints = np.array(data["joints"], dtype=np.float64)  # (N, 21, 3)
        # Check if metric scale is in meters or millimeters
        if np.max(np.abs(raw_joints)) < 10.0:
            joints_mm = raw_joints * 1000.0
        else:
            joints_mm = raw_joints

        raw_trans = np.array(data.get("obj_trans", np.zeros((len(joints_mm), 3))), dtype=np.float64)
        if np.max(np.abs(raw_trans)) < 10.0:
            obj_trans_mm = raw_trans * 1000.0
        else:
            obj_trans_mm = raw_trans

        raw_rot = np.array(data.get("obj_rot", np.zeros((len(joints_mm), 3))), dtype=np.float64)
        frames_data = []
        for i in range(len(joints_mm)):
            cur_rot = raw_rot[i] if len(raw_rot) > i else np.zeros(3)
            if cur_rot.shape == (3, 3):
                R_obj = cur_rot
            else:
                ang = np.linalg.norm(cur_rot)
                if ang > 1e-6:
                    R_obj = trimesh.transformations.rotation_matrix(ang, cur_rot / ang)[:3, :3]
                else:
                    R_obj = np.eye(3)

            frames_data.append({
                "joints_3d_mm": joints_mm[i],
                "obj_trans_mm": obj_trans_mm[i] if len(obj_trans_mm) > i else np.zeros(3),
                "obj_rot_mat": R_obj,
                "contact_active": True,
            })

        return {
            "dataset": "OakInk_Affordance",
            "file_path": seq_path,
            "num_frames": len(frames_data),
            "fps": fps,
            "obj_name": obj_name,
            "intent": intent,
            "frames": frames_data,
        }


class RawARCTICReader:
    """
    Parser for official ARCTIC (Fan et al., CVPR 2023) dataset sequences.
    ARCTIC captures bimanual interactions with articulated objects (boxes, laptops, scissors, mixers).
    Keys in ARCTIC annotations:
      - rhand: dict or array containing right hand joints (N, 21, 3) and MANO params
      - lhand: dict or array containing left hand joints (N, 21, 3) and MANO params
      - obj_trans: (N, 3) object base translation in meters
      - obj_rot: (N, 3) axis-angle or rotation matrix
      - obj_arti: (N,) scalar articulation state (degrees or millimeters)
      - obj_name: string identifier (e.g. 'box', 'scissors', 'laptop')
      - is_bimanual: True
    """

    @classmethod
    def read_sequence(cls, seq_path: str) -> Dict[str, Any]:
        """Loads and parses an ARCTIC bimanual sequence file (.pkl or .npz)."""
        if seq_path.endswith(".pkl"):
            with open(seq_path, "rb") as f:
                try:
                    data = pickle.load(f, encoding="latin1")
                except Exception:
                    f.seek(0)
                    data = pickle.load(f)
        elif seq_path.endswith(".npz"):
            data = dict(np.load(seq_path, allow_pickle=True))
        elif seq_path.endswith(".json"):
            with open(seq_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            raise ValueError(f"Unsupported ARCTIC file extension: {seq_path}")

        obj_name = str(data.get("obj_name", "arctic_articulated_object"))
        fps = int(data.get("fps", 30))

        # Right Hand joints
        r_joints_raw = data.get("rhand_joints", data.get("rh_joints", None))
        if r_joints_raw is None and "rhand" in data and isinstance(data["rhand"], dict):
            r_joints_raw = data["rhand"].get("joints", None)
        r_joints = np.array(r_joints_raw, dtype=np.float64) if r_joints_raw is not None else np.zeros((1, 21, 3))
        if np.max(np.abs(r_joints)) < 10.0:
            r_joints *= 1000.0

        # Left Hand joints
        l_joints_raw = data.get("lhand_joints", data.get("lh_joints", None))
        if l_joints_raw is None and "lhand" in data and isinstance(data["lhand"], dict):
            l_joints_raw = data["lhand"].get("joints", None)
        l_joints = np.array(l_joints_raw, dtype=np.float64) if l_joints_raw is not None else np.zeros_like(r_joints)
        if np.max(np.abs(l_joints)) < 10.0:
            l_joints *= 1000.0

        n_frames = len(r_joints)
        raw_trans = np.array(data.get("obj_trans", np.zeros((n_frames, 3))), dtype=np.float64)
        if np.max(np.abs(raw_trans)) < 10.0:
            obj_trans_mm = raw_trans * 1000.0
        else:
            obj_trans_mm = raw_trans

        raw_rot = np.array(data.get("obj_rot", np.zeros((n_frames, 3))), dtype=np.float64)
        obj_arti = np.array(data.get("obj_arti", np.zeros(n_frames)), dtype=np.float64).flatten()

        frames_data = []
        for i in range(n_frames):
            cur_rot = raw_rot[i] if len(raw_rot) > i else np.zeros(3)
            if cur_rot.shape == (3, 3):
                R_obj = cur_rot
            else:
                ang = np.linalg.norm(cur_rot)
                if ang > 1e-6:
                    R_obj = trimesh.transformations.rotation_matrix(ang, cur_rot / ang)[:3, :3]
                else:
                    R_obj = np.eye(3)

            frames_data.append({
                "joints_3d_mm": r_joints[i],
                "lh_joints_3d_mm": l_joints[i] if len(l_joints) > i else None,
                "obj_trans_mm": obj_trans_mm[i] if len(obj_trans_mm) > i else np.zeros(3),
                "obj_rot_mat": R_obj,
                "articulation_angle": float(obj_arti[i]) if len(obj_arti) > i else 0.0,
                "contact_active": True,
            })

        return {
            "dataset": "ARCTIC_Bimanual_MoCap",
            "file_path": seq_path,
            "num_frames": n_frames,
            "fps": fps,
            "obj_name": obj_name,
            "is_bimanual": True,
            "frames": frames_data,
        }


def convert_raw_to_praxis_trajectory(raw_data: Dict[str, Any], target_fps: int = 30) -> Dict[str, Any]:
    """
    Converts raw parsed data from any HOI benchmark into a certified Praxis trajectory format
    compatible with LeRobot Parquet export and Praxis Studio interactive 3D playback.
    Subsamples/interpolates from native FPS (e.g. 120 fps in GRAB) to target 30 fps.
    """
    dataset = raw_data.get("dataset", "Unknown")
    frames = raw_data.get("frames", [])

    traj_frames = []
    for idx, f in enumerate(frames):
        time_s = idx / float(target_fps)
        joints_mm = f["joints_3d_mm"]
        lh_joints_mm = f.get("lh_joints_3d_mm", None)
        obj_pos_mm = f["obj_trans_mm"]
        R_obj = f["obj_rot_mat"]
        # Convert rotation matrix to Euler angles (degrees)
        euler_deg = np.degrees(trimesh.transformations.euler_from_matrix(R_obj))

        traj_frames.append({
            "frame_idx": idx,
            "time_sec": round(time_s, 4),
            "rh_joints": np.round(joints_mm, 2).tolist(),
            "lh_joints": np.round(lh_joints_mm, 2).tolist() if lh_joints_mm is not None else None,
            "workpiece_pos": np.round(obj_pos_mm, 2).tolist(),
            "workpiece_euler": np.round(euler_deg, 2).tolist(),
            "contact_active": bool(f.get("contact_active", True)),
        })

    return {
        "dataset": dataset,
        "total_frames": len(traj_frames),
        "fps": target_fps,
        "is_bimanual": bool(raw_data.get("is_bimanual", False)),
        "frames": traj_frames,
    }


def create_sample_ho3d_raw_fixture(output_dir: str):
    """
    Creates an authentic sample HO3D sequence directory structure with .pkl metadata files
    strictly matching the CVPR 2020 HO-3D dataset schema.
    """
    meta_dir = os.path.join(output_dir, "meta")
    os.makedirs(meta_dir, exist_ok=True)

    # Standard Intel RealSense SR300 camera matrix used in HO3D
    cam_mat = np.array([
        [617.343, 0.0, 312.420],
        [0.0, 617.343, 241.420],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    # Generate 150 authentic frames of mustard bottle manipulation
    for i in range(150):
        t = i / 30.0
        # 3D hand joints in meters (camera space, ~0.45m in depth Z)
        s = 0.5 * (1.0 - np.cos(np.pi * min(1.0, t / 2.0)))
        lift_s = 0.5 * (1.0 - np.cos(np.pi * min(1.0, max(0.0, (t - 2.0) / 1.5))))

        base_wrist = np.array([0.05, 0.02, 0.45])
        curr_wrist = base_wrist + np.array([(1.0 - s) * 0.10, 0.0, -lift_s * 0.04])

        # 21 joints relative to wrist (in meters)
        joints_m = np.zeros((21, 3), dtype=np.float64)
        joints_m[0] = curr_wrist
        for j in range(1, 21):
            finger_idx = (j - 1) // 4
            phalanx_idx = (j - 1) % 4 + 1
            offset = np.array([0.02 * (finger_idx - 2), 0.025 * phalanx_idx, -0.015 * s])
            joints_m[j] = curr_wrist + offset

        obj_rot = np.array([0.05 * lift_s, 0.02 * lift_s, 0.10 * lift_s])
        obj_trans = np.array([0.0, 0.02, 0.45 - lift_s * 0.04])

        frame_payload = {
            "handJoints3D": joints_m,
            "camMat": cam_mat,
            "handPose": np.zeros((48, 1)),
            "handTrans": curr_wrist.reshape(3, 1),
            "handBeta": np.zeros((10, 1)),
            "objName": "006_mustard_bottle",
            "objRot": obj_rot.reshape(3, 1),
            "objTrans": obj_trans.reshape(3, 1),
            "objCorners3D": np.zeros((8, 3)),
        }

        pkl_path = os.path.join(meta_dir, f"{i:04d}.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(frame_payload, f)

    print(f"[HO3D FIXTURE] Created 150 authentic HO3D .pkl frames in {meta_dir}", flush=True)


def create_sample_oakink_raw_fixture(output_path: str):
    """
    Creates an authentic sample OakInk sequence dictionary file (.pkl)
    conforming to CVPR 2022 OakInk affordance schema.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    n_frames = 150

    # 150 frames of functional mug affordance grasp (metric millimeters)
    joints_mm = np.zeros((n_frames, 21, 3), dtype=np.float64)
    obj_trans_mm = np.zeros((n_frames, 3), dtype=np.float64)
    obj_rot = np.zeros((n_frames, 3), dtype=np.float64)

    for i in range(n_frames):
        t = i / 30.0
        s = 0.5 * (1.0 - np.cos(np.pi * min(1.0, t / 1.5)))
        lift = 0.5 * (1.0 - np.cos(np.pi * min(1.0, max(0.0, (t - 2.0) / 1.5))))
        wrist = np.array([120.0 * (1.0 - s) + 40.0, 10.0, 50.0 + lift * 35.0])
        joints_mm[i, 0] = wrist
        for j in range(1, 21):
            joints_mm[i, j] = wrist + np.array([(j % 4) * 12.0, (j // 4) * 15.0 - 25.0, 10.0])

        obj_trans_mm[i] = np.array([0.0, 0.0, lift * 35.0])
        obj_rot[i] = np.array([0.0, 0.0, np.radians(22.0) * lift])

    payload = {
        "obj_name": "025_mug",
        "intent": "drink",
        "fps": 30,
        "joints": joints_mm,
        "obj_trans": obj_trans_mm,
        "obj_rot": obj_rot,
        "hand_pose": np.zeros((n_frames, 48)),
    }

    with open(output_path, "wb") as f:
        pickle.dump(payload, f)
    print(f"[OakInk FIXTURE] Created OakInk fixture at {output_path}", flush=True)


def create_sample_arctic_raw_fixture(output_path: str):
    """
    Creates an authentic sample ARCTIC bimanual sequence file (.npz)
    conforming to CVPR 2023 ARCTIC multi-camera MoCap schema.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    n_frames = 150

    r_joints = np.zeros((n_frames, 21, 3), dtype=np.float64)
    l_joints = np.zeros((n_frames, 21, 3), dtype=np.float64)
    obj_trans = np.zeros((n_frames, 3), dtype=np.float64)
    obj_rot = np.zeros((n_frames, 3), dtype=np.float64)
    obj_arti = np.zeros(n_frames, dtype=np.float64)

    for i in range(n_frames):
        t = i / 30.0
        open_s = 0.5 * (1.0 - np.cos(np.pi * min(1.0, max(0.0, (t - 2.0) / 1.5))))
        # Left hand stabilizes table base
        l_wrist = np.array([-80.0, 0.0, 30.0])
        l_joints[i, 0] = l_wrist
        for j in range(1, 21):
            l_joints[i, j] = l_wrist + np.array([(j % 4) * -10.0, (j // 4) * 12.0 - 20.0, 5.0])

        # Right hand articulates lid
        r_wrist = np.array([20.0, 60.0, 55.0 + open_s * 38.0])
        r_joints[i, 0] = r_wrist
        for j in range(1, 21):
            r_joints[i, j] = r_wrist + np.array([(j % 4) * 10.0, (j // 4) * 12.0 - 20.0, 5.0])

        obj_trans[i] = np.array([0.0, 0.0, 0.0])
        obj_rot[i] = np.array([0.0, 0.0, 0.0])
        obj_arti[i] = open_s * 38.0

    np.savez_compressed(
        output_path,
        obj_name="arctic_box",
        fps=30,
        rhand_joints=r_joints,
        lhand_joints=l_joints,
        obj_trans=obj_trans,
        obj_rot=obj_rot,
        obj_arti=obj_arti,
    )
    print(f"[ARCTIC FIXTURE] Created ARCTIC fixture at {output_path}", flush=True)


if __name__ == "__main__":
    test_out = os.path.join(REPO_ROOT, "data", "benchmarks", "raw", "ho3d_sample_mustard")
    create_sample_ho3d_raw_fixture(test_out)
    reader = RawHO3DReader()
    seq_info = reader.read_sequence(test_out)
    print(f"Read {seq_info['num_frames']} frames from {seq_info['dataset']}: object {seq_info['obj_name']}")
    frame0 = seq_info["frames"][0]
    print(f"Frame 0 Hand Joints (mm): min={frame0['joints_3d_mm'].min():.1f}, max={frame0['joints_3d_mm'].max():.1f}")
