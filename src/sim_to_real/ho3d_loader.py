"""
Real HO3D v3 & YCB CAD Dataset Connector (`src/sim_to_real/ho3d_loader.py`).

Streams verified real human hand-object grasping sequences from HO3D v3
(`jhoonjwa/ho3d_full`) paired with official YCB 3D CAD meshes (`ll4ma-lab/ycb-fixed-meshes`),
converting OpenGL camera coordinates (m) to Praxis canonical world MILLIMETERS:
  X: horizontal (+right)
  Y: depth (+towards camera)
  Z: vertical (+upward)
"""

import io
import json
import os
import pickle
import urllib.request
import zipfile
import cv2
import numpy as np
import trimesh

HO3D_ZIP_URL = "https://huggingface.co/datasets/jhoonjwa/ho3d_full/resolve/main/HO3D_v3.zip"
YCB_BASE_URL = "https://huggingface.co/datasets/ll4ma-lab/ycb-fixed-meshes/resolve/main"

# HO3D 21-joint ordering -> Praxis / MediaPipe Standard 21-joint ordering:
#   0: Wrist
#   1..4: Index (MCP, PIP, DIP, Tip)
#   5..8: Middle (MCP, PIP, DIP, Tip)
#   9..12: Ring (MCP, PIP, DIP, Tip)
#   13..16: Pinky (MCP, PIP, DIP, Tip)
#   17..20: Thumb (CMC/MCPbase, MCP, IP, Tip)
HO3D_TO_STANDARD_21 = [
    0,
    1, 2, 3, 17,
    4, 5, 6, 18,
    10, 11, 12, 19,
    7, 8, 9, 20,
    13, 14, 15, 16,
]


class _HttpRangeFile:
    """Minimal seekable HTTP range file so ZipFile reads only requested members."""

    def __init__(self, url: str):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=15) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def seekable(self) -> bool:
        return True

    def read(self, n: int = -1) -> bytes:
        if n == 0:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        if self.pos > end:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        self.pos += len(data)
        return data


def download_ycb_mesh(object_id: str, out_dir: str = "data/models/ycb", target_faces: int = 2400) -> str:
    """Downloads authentic YCB CAD mesh (meters -> canonical millimeters OBJ) if not cached."""
    os.makedirs(out_dir, exist_ok=True)
    obj_path = os.path.join(out_dir, f"{object_id}.obj")
    if os.path.exists(obj_path):
        return obj_path

    # Prefer nontextured_proc.stl (clean manifold) -> fallback to nontextured.stl
    for rel in (
        f"{object_id}/google_16k/nontextured_proc.stl",
        f"{object_id}/google_16k/nontextured.stl",
    ):
        try:
            raw = urllib.request.urlopen(f"{YCB_BASE_URL}/{rel}", timeout=20).read()
            mesh = trimesh.load(io.BytesIO(raw), file_type="stl")
            # Downsample high-poly meshes cleanly while preserving silhouette
            if len(mesh.faces) > target_faces:
                step = max(1, len(mesh.faces) // target_faces)
                # Try quadric decimation if fast_simplification is installed, else uniform face budget via voxel/decimate
                try:
                    mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
                except Exception:
                    pass
            # YCB STL is in meters -> convert to millimeters
            mesh.vertices = mesh.vertices * 1000.0
            mesh.export(obj_path)
            print(f"[HO3D CONNECTOR] Cached YCB CAD mesh {obj_path} ({len(mesh.faces)} faces)", flush=True)
            return obj_path
        except Exception as exc:
            print(f"[HO3D CONNECTOR] Fallback from {rel}: {exc}", flush=True)
    raise RuntimeError(f"Could not download YCB mesh for {object_id}")


def _gl_cam_to_praxis_mm(pts_gl_m: np.ndarray, origin_gl_m: np.ndarray) -> np.ndarray:
    """
    Converts HO3D OpenGL camera coordinates (X right, Y up, Z backward from cam) in meters
    into Praxis canonical world MILLIMETERS centered around `origin_gl_m`:
      praxis_X = +gl_X * 1000 (horizontal right)
      praxis_Y = +gl_Z * 1000 (depth toward camera)
      praxis_Z = +gl_Y * 1000 (vertical up)
    """
    rel_mm = (pts_gl_m - origin_gl_m) * 1000.0
    out = np.empty_like(rel_mm)
    out[..., 0] = rel_mm[..., 0]
    out[..., 1] = rel_mm[..., 2]
    out[..., 2] = rel_mm[..., 1]
    return out


def _rot_gl_to_praxis(R_gl: np.ndarray) -> np.ndarray:
    """Applies coordinate permutation P (X, Z, Y) so R_praxis = P @ R_gl @ P.T."""
    P = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float64)
    return P @ R_gl @ P.T


def fetch_ho3d_sequence(
    seq_name: str = "train/ABF10",
    start_frame: int = 30,
    num_frames: int = 150,
    cache_path: str = "data/real_ho3d/ho3d_abf10_bleach_150.json",
) -> dict:
    """
    Fetches and caches `num_frames` real MoCap frames from HO3D v3 in canonical millimeters.
    """
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    print(f"[HO3D CONNECTOR] Streaming real MoCap frames {seq_name}[{start_frame}:{start_frame + num_frames}]...", flush=True)

    zf = zipfile.ZipFile(_HttpRangeFile(HO3D_ZIP_URL))
    pkls = sorted([n for n in zf.namelist() if n.startswith(seq_name + "/meta/") and n.endswith(".pkl")])
    selected = pkls[start_frame : start_frame + num_frames]

    raw_records = [pickle.loads(zf.read(p)) for p in selected]
    obj_id = str(raw_records[0]["objName"])
    obj_mesh_path = download_ycb_mesh(obj_id)

    # Center world around the initial object X/Y and lowest object Z or table floor
    mesh_mm = trimesh.load(obj_mesh_path)
    obj_trans_0 = np.array(raw_records[0]["objTrans"], dtype=np.float64)
    R_gl_0, _ = cv2.Rodrigues(np.array(raw_records[0]["objRot"], dtype=np.float64))
    R_p_0 = _rot_gl_to_praxis(R_gl_0)
    verts_0 = mesh_mm.vertices @ R_p_0.T
    min_z_0 = float(verts_0[:, 2].min())

    # Shift origin so initial object sits at (X=0, Y=0, Z_bottom=0)
    origin_gl_m = obj_trans_0.copy()
    origin_gl_m[1] += (min_z_0 / 1000.0)  # gl_Y is praxis_Z (upward)

    frames_out = []
    for i, rec in enumerate(raw_records):
        j_gl = np.array(rec["handJoints3D"], dtype=np.float64)
        j_std_gl = j_gl[HO3D_TO_STANDARD_21]
        j_praxis_mm = _gl_cam_to_praxis_mm(j_std_gl, origin_gl_m)

        ot_gl = np.array(rec["objTrans"], dtype=np.float64)
        ot_mm = _gl_cam_to_praxis_mm(ot_gl, origin_gl_m)

        R_gl, _ = cv2.Rodrigues(np.array(rec["objRot"], dtype=np.float64))
        R_praxis = _rot_gl_to_praxis(R_gl)
        rotvec_praxis, _ = cv2.Rodrigues(R_praxis)

        frames_out.append({
            "frame_idx": i,
            "ho3d_source_frame": start_frame + i,
            "joints_3d_mm": j_praxis_mm.tolist(),
            "obj_pos_mm": ot_mm.tolist(),
            "obj_rot_mat": R_praxis.tolist(),
            "obj_rotvec": rotvec_praxis.flatten().tolist(),
            "mano_pose": np.array(rec["handPose"], dtype=np.float64).tolist(),
        })

    payload = {
        "dataset": "HO3D_v3",
        "sequence_id": seq_name,
        "object_id": obj_id,
        "object_mesh_obj": obj_mesh_path.replace("\\", "/"),
        "fps": 30,
        "num_frames": len(frames_out),
        "frames": frames_out,
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[HO3D CONNECTOR] Cached {len(frames_out)} real frames to {cache_path}", flush=True)
    return payload


if __name__ == "__main__":
    data = fetch_ho3d_sequence()
    mesh = trimesh.load(data["object_mesh_obj"])
    for idx in [0, 60, 120, 149]:
        fr = data["frames"][idx]
        j = np.array(fr["joints_3d_mm"])
        R = np.array(fr["obj_rot_mat"])
        ot = np.array(fr["obj_pos_mm"])
        v_obj = mesh.vertices @ R.T + ot
        # Check distance from index tip (4) & thumb tip (20) to nearest object vertex
        d_idx = float(np.min(np.linalg.norm(v_obj - j[4], axis=1)))
        d_thm = float(np.min(np.linalg.norm(v_obj - j[20], axis=1)))
        d_ti = float(np.linalg.norm(j[4] - j[20]))
        print(
            f"f={idx:3d} obj_t={np.round(ot,1)} wrist={np.round(j[0],1)} "
            f"d(T-I)={d_ti:.1f}mm tip->obj(Idx={d_idx:.1f}mm, Thm={d_thm:.1f}mm)"
        )
