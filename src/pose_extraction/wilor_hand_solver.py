"""
GPU RGB-to-3D Hand Mesh & Pose Solver via WiLoR (`src/pose_extraction/wilor_hand_solver.py`).

Uses `WiLorHandPose3dEstimationPipeline` (YOLO hand detector + ViT RGB-to-3D MANO regressor)
on CUDA GPU to robustly track both hands even on macro close-ups and heavy occlusions where
MediaPipe's palm detector drops out.

Applies the full Praxis physical constraint stack:
- Persistent temporal chirality tracking (`RH` stays `RH`, `LH` stays `LH`)
- Fixed-camera depth band + rigid bone lengths + wrist angular velocity limit (`<= 10 rad/s`)
- Inter-hand non-penetration (`LH ∩ RH = empty`, `>= 12 mm`)
- Live analytical SDF Non-Penetration Contact Barrier (`SDF >= 0.5 mm`)
"""

import os
from typing import Dict, List, Optional

import cv2
import numpy as np
from scipy.signal import savgol_filter

from src.physics_sanitizer.kinematic_physics_constraints import (
    enforce_rigid_bone_lengths_and_joint_limits,
    enforce_wrist_angular_velocity_limit,
)

M_CV2GL = np.diag([1.0, -1.0, -1.0])


def _install_chumpy_shim() -> None:
    """
    Registers a lightweight pure-Python `chumpy` shim in `sys.modules` when `chumpy` is
    not installed (Python 3.12/3.13+ compatibility), allowing `MANO_RIGHT.pkl` to unpickle
    cleanly into standard NumPy arrays without legacy C++/Python-2 `chumpy` builds.
    """
    import sys
    import types

    # Only skip if a real on-disk `chumpy` package is installed; always refresh our in-memory shim
    existing = sys.modules.get("chumpy")
    if existing is not None and getattr(existing, "__file__", None):
        return
    try:
        if existing is None:
            import chumpy  # noqa: F401
            return
    except ImportError:
        pass

    class _ChObj:
        def __init__(self, *args, **kwargs):
            self.r = np.array([])

        def __setstate__(self, state):
            if isinstance(state, dict):
                self.__dict__.update(state)
                if "x" in state:
                    self.r = np.asarray(state["x"])
                elif "a" in state and hasattr(state["a"], "r"):
                    self.r = np.asarray(state["a"].r)
                elif "a" in state:
                    self.r = np.asarray(state["a"])
            elif isinstance(state, (list, tuple)) and state:
                self.r = np.asarray(state[0])

        @property
        def shape(self):
            return np.asarray(self.r).shape

        @property
        def dtype(self):
            return np.asarray(self.r).dtype

        def astype(self, dt):
            return np.asarray(self.r, dtype=dt)

        def __getitem__(self, item):
            return np.asarray(self.r)[item]

        def __len__(self):
            return len(np.asarray(self.r))

        def __array__(self, dtype=None, copy=None):
            return np.asarray(self.r, dtype=dtype)

        def __getattr__(self, name):
            return getattr(np.asarray(self.r), name)

    class _FallbackMod(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return _ChObj

    for mod_name in ("chumpy", "chumpy.ch", "chumpy.reordering", "chumpy.ch_ops", "chumpy.utils"):
        fm = _FallbackMod(mod_name)
        fm.Ch = _ChObj
        fm.array = lambda x, *a, **kw: np.asarray(x)
        fm.zeros = np.zeros
        fm.ones = np.ones
        sys.modules[mod_name] = fm
    sys.modules["chumpy"].ch = sys.modules["chumpy.ch"]


class WiLoRHandSolver:
    """
    Drop-in GPU replacement for `MonocularHandSolver` powered by `wilor-mini` (ViT + MANO).
    """

    def __init__(self, device: str = "cuda"):
        _install_chumpy_shim()
        import torch
        from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
            WiLorHandPose3dEstimationPipeline,
        )

        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.pipe = WiLorHandPose3dEstimationPipeline(
            device=self.device,
            dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
            verbose=False,
        )

    @staticmethod
    def _smooth_track(
        raw_3d: List[Optional[np.ndarray]],
        raw_2d: List[Optional[np.ndarray]],
        fps: float,
    ) -> tuple:
        n_frames = len(raw_3d)
        valid_idx = [i for i, p in enumerate(raw_3d) if p is not None]
        if not valid_idx:
            return raw_3d, raw_2d, 0

        # 1. Fixed-camera depth band clamp [Z_med - 160, Z_med + 160] mm + strict invariant palm scale
        z_med = float(np.median([raw_3d[i][0, 2] for i in valid_idx]))
        palm_lens = [float(np.linalg.norm(raw_3d[i][9] - raw_3d[i][0])) for i in valid_idx]
        palm_med = float(np.clip(np.median(palm_lens), 80.0, 96.0))
        clamped_3d = list(raw_3d)
        for i in valid_idx:
            pts = clamped_3d[i].copy()
            cur_palm_raw = float(np.linalg.norm(pts[9] - pts[0]))
            if cur_palm_raw < 25.0:
                clamped_3d[i] = None
                continue
            z0 = float(pts[0, 2])
            z0_c = float(np.clip(z0, z_med - 160.0, z_med + 160.0))
            if abs(z0_c - z0) > 1e-3 and z0 > 50.0:
                r = z0_c / z0
                pts[:, 2] += (z0_c - z0)
                pts[:, 0] *= r
                pts[:, 1] *= r
            # Lock hand size strictly to exact clip-invariant adult palm length (zero shrinking!)
            cur_palm = float(np.linalg.norm(pts[9] - pts[0]))
            if cur_palm > 5.0:
                scale_r = palm_med / cur_palm
                if abs(scale_r - 1.0) > 1e-3:
                    wrist = pts[0:1].copy()
                    pts = wrist + (pts - wrist) * scale_r
            clamped_3d[i] = pts
        valid_idx = [i for i, p in enumerate(clamped_3d) if p is not None]

        # 1b. Anti-Teleportation 3D spike filter (reject single-frame jumps > 40 mm from both neighbors)
        for k in range(1, len(valid_idx) - 1):
            ip, ic, inx = valid_idx[k - 1], valid_idx[k], valid_idx[k + 1]
            if clamped_3d[ip] is None or clamped_3d[ic] is None or clamped_3d[inx] is None:
                continue
            if ic - ip <= 3 and inx - ic <= 3:
                d_prev = float(np.linalg.norm(clamped_3d[ic][0] - clamped_3d[ip][0]))
                d_next = float(np.linalg.norm(clamped_3d[ic][0] - clamped_3d[inx][0]))
                d_span = float(np.linalg.norm(clamped_3d[inx][0] - clamped_3d[ip][0]))
                if d_prev > 40.0 and d_next > 40.0 and d_span < 45.0:
                    clamped_3d[ic] = None
        valid_idx = [i for i, p in enumerate(clamped_3d) if p is not None]

        # 2. Interpolate short occlusion gaps (<= 45 frames = 1.5s at 30 fps)
        interp_3d = list(clamped_3d)
        interp_2d = list(raw_2d)
        for k in range(len(valid_idx) - 1):
            a, b = valid_idx[k], valid_idx[k + 1]
            gap = b - a
            if 1 < gap <= 45:
                for t in range(a + 1, b):
                    alpha = (t - a) / float(gap)
                    interp_3d[t] = (1.0 - alpha) * clamped_3d[a] + alpha * clamped_3d[b]
                    interp_2d[t] = (1.0 - alpha) * raw_2d[a] + alpha * raw_2d[b]

        # 3. Savitzky-Golay smoothing over continuous spans
        smooth_3d = list(interp_3d)
        smooth_2d = list(interp_2d)
        i = 0
        while i < n_frames:
            if interp_3d[i] is None:
                i += 1
                continue
            j = i
            while j < n_frames and interp_3d[j] is not None:
                j += 1
            span = j - i
            if span >= 7:
                a3 = np.stack(interp_3d[i:j], axis=0)
                a2 = np.stack(interp_2d[i:j], axis=0)
                win = min(7, span if span % 2 == 1 else span - 1)
                if win >= 5:
                    for j_idx in range(21):
                        for ax in range(3):
                            a3[:, j_idx, ax] = savgol_filter(a3[:, j_idx, ax], win, 2)
                        for ax in range(2):
                            a2[:, j_idx, ax] = savgol_filter(a2[:, j_idx, ax], win, 2)
                for off in range(span):
                    smooth_3d[i + off] = a3[off]
                    smooth_2d[i + off] = a2[off]
            i = j

        # 4. Rigid bone lengths & wrist angular velocity limit
        smooth_3d = enforce_rigid_bone_lengths_and_joint_limits(smooth_3d)
        smooth_3d = enforce_wrist_angular_velocity_limit(smooth_3d, fps=fps, max_omega_rad_s=10.0)
        return smooth_3d, smooth_2d, len(valid_idx)

    def solve_video(
        self,
        video_path: str,
        fx: float = 615.197998,
        fy: float = 615.421997,
        cx: float = 319.467987,
        cy: float = 243.682999,
        origin_wp_cam_mm: Optional[np.ndarray] = None,
        num_hands: int = 2,
        workpiece_poses: Optional[List[Dict]] = None,
        workpiece_half_extents_mm: Optional[List[float]] = None,
        sdf_clearance_mm: float = 0.5,
    ) -> Dict:
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        fps_vid = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0

        rh_raw_3d: List[Optional[np.ndarray]] = []
        rh_raw_2d: List[Optional[np.ndarray]] = []
        lh_raw_3d: List[Optional[np.ndarray]] = []
        lh_raw_2d: List[Optional[np.ndarray]] = []
        rh_raw_verts: List[Optional[np.ndarray]] = []
        lh_raw_verts: List[Optional[np.ndarray]] = []
        mano_faces_list: Optional[List[List[int]]] = None
        for _obj in (
            self.pipe,
            getattr(self.pipe, "wilor_model", None),
            getattr(getattr(self.pipe, "wilor_model", None), "mano", None),
            getattr(self.pipe, "mano", None),
        ):
            if _obj is None:
                continue
            for _attr in ("mano_faces", "faces", "faces_tensor"):
                _f = getattr(_obj, _attr, None)
                if _f is not None:
                    try:
                        _arr = _f.detach().cpu().numpy() if hasattr(_f, "detach") else np.asarray(_f)
                        if _arr.ndim == 2 and _arr.shape[1] == 3 and _arr.shape[0] > 100:
                            mano_faces_list = _arr.astype(np.int32).tolist()
                            break
                    except Exception:
                        pass
            if mano_faces_list is not None:
                break

        last_rh_c: Optional[np.ndarray] = None
        last_lh_c: Optional[np.ndarray] = None
        f_counter = 0

        while True:
            ret, bgr = cap.read()
            if not ret or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            outputs = self.pipe.predict(rgb)

            cands = []
            for hand_data in outputs or []:
                preds = hand_data.get("wilor_preds", hand_data)
                kp3 = preds.get("pred_keypoints_3d")
                cam_t = hand_data.get("pred_cam_t_full")
                if cam_t is None:
                    cam_t = preds.get("pred_cam_t_full")
                if kp3 is None:
                    continue

                pts_local_m = np.asarray(kp3, dtype=np.float64).reshape(-1, 3)[:21]
                # Center local 3D hand at wrist (0) in mm — keep WiLoR's SOTA articulation,
                # NEVER use WiLoR's f=5000px `pred_cam_t_full` (which pushes hands 4-6 meters away!)
                pts_local_mm = (pts_local_m - pts_local_m[0:1]) * 1000.0
                # Anchor local palm length to physiological adult scale (~86 mm)
                cur_palm = float(np.linalg.norm(pts_local_mm[9] - pts_local_mm[0]))
                palm_scale = (86.0 / cur_palm) if cur_palm > 5.0 else 1.0
                pts_local_mm = pts_local_mm * palm_scale

                # Capture wrist-relative watertight MANO 778-vertex mesh every 3rd frame (10 Hz)
                verts_local_three = None
                if f_counter % 3 == 0:
                    raw_v = preds.get("pred_vertices")
                    if raw_v is not None:
                        v_m = np.asarray(raw_v, dtype=np.float64).reshape(-1, 3)
                        if v_m.shape[0] == 778:
                            v_local_mm = (v_m - pts_local_m[0:1]) * 1000.0 * palm_scale
                            verts_local_three = v_local_mm @ M_CV2GL.T
                    if mano_faces_list is None and preds.get("mano_faces") is not None:
                        mano_faces_list = np.asarray(preds["mano_faces"], dtype=np.int32).tolist()

                kp2 = preds.get("pred_keypoints_2d")
                if kp2 is not None:
                    p2_arr = np.asarray(kp2, dtype=np.float64).reshape(-1, 2)[:21]
                    if np.max(np.abs(p2_arr)) > 2.0:
                        p2_px = p2_arr
                        p2_norm = np.column_stack([p2_arr[:, 0] / float(w), p2_arr[:, 1] / float(h)])
                    else:
                        p2_norm = p2_arr
                        p2_px = np.column_stack([p2_arr[:, 0] * float(w), p2_arr[:, 1] * float(h)])
                else:
                    # Fallback projection from WiLoR cam_t if 2D keypoints absent
                    t_m = np.asarray(cam_t, dtype=np.float64).reshape(3) if cam_t is not None else np.array([0.0, 0.0, 0.75])
                    tmp_cam = (pts_local_m + t_m[None, :]) * 1000.0
                    z_safe = np.clip(tmp_cam[:, 2], 50.0, None)
                    u_px = fx * (tmp_cam[:, 0] / z_safe) + cx
                    v_px = fy * (tmp_cam[:, 1] / z_safe) + cy
                    p2_px = np.column_stack([u_px, v_px])
                    p2_norm = np.column_stack([u_px / float(w), v_px / float(h)])

                # Solve exact metric 3D camera translation in our calibrated camera (fx, fy, cx, cy)
                from src.pose_extraction.monocular_hand_solver import MonocularHandSolver
                K_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
                t_cam_mm = MonocularHandSolver._solve_linear_perspective_translation(pts_local_mm, p2_px, K_mat)
                # Keep biological palm-ruler metric depth [180, 1400] mm (do NOT force macro 280mm shots to 750mm!)
                z_clamped = float(np.clip(t_cam_mm[2], 180.0, 1400.0))
                if abs(z_clamped - t_cam_mm[2]) > 1e-3 and t_cam_mm[2] > 50.0:
                    t_cam_mm[0] = (float(p2_px[0, 0]) - cx) * z_clamped / fx
                    t_cam_mm[1] = (float(p2_px[0, 1]) - cy) * z_clamped / fy
                    t_cam_mm[2] = z_clamped
                pts_cam_mm = pts_local_mm + t_cam_mm[None, :]

                c2 = p2_norm.mean(axis=0)
                w2 = p2_norm[0]
                is_right_flag = hand_data.get("is_right")
                if is_right_flag is None:
                    is_right_flag = preds.get("is_right")
                is_right_bool = None if is_right_flag is None else bool(float(is_right_flag) >= 0.5)

                # Chirality-aware Non-Superposition:
                # - Same-hand duplicate: suppress if centroid < 0.08 or wrist < 0.06
                # - Opposite-hand bimanual grasp (e.g. holding a 40mm padlock): allow close hands,
                #   only suppress if wrists are literally identical (< 0.025)
                is_dup = False
                for existing in cands:
                    same_side = (is_right_bool is None or existing[3] is None or is_right_bool == existing[3])
                    dc = float(np.linalg.norm(c2 - existing[2]))
                    dw = float(np.linalg.norm(w2 - existing[1][0]))
                    if same_side and (dc < 0.08 or dw < 0.06):
                        is_dup = True
                        break
                    if (not same_side) and dw < 0.025:
                        is_dup = True
                        break
                if is_dup:
                    continue
                cands.append((pts_cam_mm, p2_norm, c2, is_right_bool, verts_local_three))

            # Chirality assignment: respect WiLoR's explicit `is_right` classifier first,
            # falling back to egocentric horizontal ordering (u_LH < u_RH) when ambiguous.
            cur_rh = None
            cur_lh = None
            cur_rh_v = None
            cur_lh_v = None
            if len(cands) >= 2:
                # Prefer a clean (LH, RH) pair when WiLoR explicitly distinguishes both sides
                lh_cands = [c for c in cands if c[3] is False]
                rh_cands = [c for c in cands if c[3] is True]
                if lh_cands and rh_cands:
                    c_l = min(lh_cands, key=lambda c: float(c[1][0, 0]))
                    c_r = max(rh_cands, key=lambda c: float(c[1][0, 0]))
                    cur_lh, cur_rh = (c_l[0], c_l[1]), (c_r[0], c_r[1])
                    cur_lh_v, cur_rh_v = c_l[4], c_r[4]
                    last_lh_c, last_rh_c = c_l[2], c_r[2]
                else:
                    c_sorted = sorted(cands[:2], key=lambda c: float(c[1][0, 0]))
                    cur_lh, cur_rh = (c_sorted[0][0], c_sorted[0][1]), (c_sorted[1][0], c_sorted[1][1])
                    cur_lh_v, cur_rh_v = c_sorted[0][4], c_sorted[1][4]
                    last_lh_c, last_rh_c = c_sorted[0][2], c_sorted[1][2]
            elif len(cands) == 1:
                c0 = cands[0]
                if c0[3] is True:
                    cur_rh, cur_rh_v, last_rh_c = (c0[0], c0[1]), c0[4], c0[2]
                elif c0[3] is False:
                    cur_lh, cur_lh_v, last_lh_c = (c0[0], c0[1]), c0[4], c0[2]
                else:
                    wu = float(c0[1][0, 0])
                    if wu < 0.44:
                        cur_lh, cur_lh_v, last_lh_c = (c0[0], c0[1]), c0[4], c0[2]
                    elif wu > 0.56:
                        cur_rh, cur_rh_v, last_rh_c = (c0[0], c0[1]), c0[4], c0[2]
                    else:
                        d_rh = float(np.linalg.norm(c0[2] - last_rh_c)) if last_rh_c is not None else 9.9
                        d_lh = float(np.linalg.norm(c0[2] - last_lh_c)) if last_lh_c is not None else 9.9
                        if d_rh <= d_lh:
                            cur_rh, cur_rh_v, last_rh_c = (c0[0], c0[1]), c0[4], c0[2]
                        else:
                            cur_lh, cur_lh_v, last_lh_c = (c0[0], c0[1]), c0[4], c0[2]

            rh_raw_3d.append(cur_rh[0] if cur_rh else None)
            rh_raw_2d.append(cur_rh[1] if cur_rh else None)
            lh_raw_3d.append(cur_lh[0] if cur_lh else None)
            lh_raw_2d.append(cur_lh[1] if cur_lh else None)
            rh_raw_verts.append(cur_rh_v)
            lh_raw_verts.append(cur_lh_v)
            f_counter += 1

        cap.release()
        n_frames = len(rh_raw_3d)

        rh_s3, rh_s2, rh_det = self._smooth_track(rh_raw_3d, rh_raw_2d, fps_vid)
        lh_s3, lh_s2, lh_det = self._smooth_track(lh_raw_3d, lh_raw_2d, fps_vid)

        # Inter-hand non-penetration (>= 12 mm)
        for idx in range(n_frames):
            if rh_s3[idx] is not None and lh_s3[idx] is not None:
                dists = np.linalg.norm(rh_s3[idx][:, None, :] - lh_s3[idx][None, :, :], axis=-1)
                min_d = float(np.min(dists))
                if min_d < 12.0:
                    vec = rh_s3[idx][9] - lh_s3[idx][9]
                    vn = float(np.linalg.norm(vec))
                    sdir = (vec / vn) if vn > 1e-3 else np.array([1.0, 0.0, 0.0])
                    push = 0.5 * (13.0 - min_d)
                    rh_s3[idx] = rh_s3[idx] + sdir[None, :] * push
                    lh_s3[idx] = lh_s3[idx] - sdir[None, :] * push

        origin = np.zeros(3, dtype=np.float64) if origin_wp_cam_mm is None else np.asarray(origin_wp_cam_mm, dtype=np.float64)
        zeros_3d = [[0.0, 0.0, 0.0] for _ in range(21)]
        zeros_2d = [[-1.0, -1.0] for _ in range(21)]

        use_sdf = workpiece_poses is not None and workpiece_half_extents_mm is not None
        if use_sdf:
            from scipy.spatial.transform import Rotation as Rot
            from src.physics_sanitizer.sdf import project_joints_outside_box_sdf
            he_arr = np.asarray(workpiece_half_extents_mm, dtype=np.float64)
        max_pen_before = 0.0
        max_pen_after = 0.0
        projected_total = 0

        def _fmt(s3_list, s2_list):
            nonlocal max_pen_before, max_pen_after, projected_total
            o3, o2 = [], []
            for idx in range(n_frames):
                if s3_list[idx] is not None:
                    pts_three = (s3_list[idx] - origin) @ M_CV2GL.T
                    if use_sdf and idx < len(workpiece_poses):
                        wp_f = workpiece_poses[idx]
                        wp_pos = wp_f.get("workpiece_pos")
                        wp_quat = wp_f.get("workpiece_quat")
                        if wp_pos is not None:
                            R_mat = Rot.from_quat(wp_quat).as_matrix() if wp_quat is not None else np.eye(3)
                            pts_three, s_stat = project_joints_outside_box_sdf(
                                pts_three, np.asarray(wp_pos, dtype=np.float64), R_mat, he_arr, sdf_clearance_mm
                            )
                            max_pen_before = max(max_pen_before, s_stat["max_penetration_before_mm"])
                            max_pen_after = max(max_pen_after, s_stat["max_penetration_after_mm"])
                            projected_total += s_stat["projected_joints"]
                    o3.append(np.round(pts_three, 2).tolist())
                    o2.append(np.round(s2_list[idx], 5).tolist())
                else:
                    o3.append(zeros_3d)
                    o2.append(zeros_2d)
            return o3, o2

        rh_o3, rh_o2 = _fmt(rh_s3, rh_s2)
        lh_o3, lh_o2 = _fmt(lh_s3, lh_s2)
        # Pack sparse wrist-relative MANO 778-vertex keyframes (every 3rd frame -> ~10 Hz, compact JSON)
        mano_rh_kf = {
            str(i): np.round(v, 1).tolist()
            for i, v in enumerate(rh_raw_verts)
            if v is not None
        }
        mano_lh_kf = {
            str(i): np.round(v, 1).tolist()
            for i, v in enumerate(lh_raw_verts)
            if v is not None
        }

        return {
            "n_frames": n_frames,
            "width": w,
            "height": h,
            "detected_frames": int(rh_det),
            "tracked_frames": int(sum(1 for x in rh_s3 if x is not None)),
            "lh_detected_frames": int(lh_det),
            "lh_tracked_frames": int(sum(1 for x in lh_s3 if x is not None)),
            "rh_joints_3d": rh_o3,
            "rh_joints_2d": rh_o2,
            "lh_joints_3d": lh_o3,
            "lh_joints_2d": lh_o2,
            "mano_faces": mano_faces_list,
            "mano_rh_keyframes": mano_rh_kf,
            "mano_lh_keyframes": mano_lh_kf,
            "sdf_audit": {
                "enabled": use_sdf,
                "max_penetration_before_mm": round(max_pen_before, 3),
                "max_penetration_after_mm": round(max_pen_after, 3),
                "projected_joints_total": int(projected_total),
            },
        }
