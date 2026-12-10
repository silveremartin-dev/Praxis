"""
Blind Monocular 2D-to-3D Hand Pose Solver v2 (`src/pose_extraction/monocular_hand_solver.py`).

Operates STRICTLY on 2D RGB video frames + camera intrinsics (zero access to MoCap ground truth):
1. Runs MediaPipe HandLandmarker (21 2D image landmarks + 21 camera-oriented 3D world landmarks).
2. Calibrates local hand scale via the multi-bone anthropometric palmar ruler
   (median scale across metacarpals I-V: [36.8, 87.8, 91.8, 83.3, 78.9] mm).
3. Solves for the globally optimal 3D wrist translation t = (tx, ty, tz) via weighted Huber-IRLS
   Linear Perspective Least-Squares (42 equations, 3 unknowns) — eliminating planar PnP rotation flips.
4. Refines per-joint (X, Y) along exact pinhole rays with rigid bone-length preservation.
5. Applies rolling-median depth despiking + Savitzky-Golay temporal smoothing.
6. Evaluates Absolute 3D MPJPE (mm), Root-Relative 3D MPJPE (mm), and 2D Pixel Error (px) vs MoCap.
"""

import os
from typing import Dict, List, Optional

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
from scipy.signal import medfilt, savgol_filter

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DEFAULT_MODEL_PATH = os.path.join(REPO_ROOT, "data", "models", "hand_landmarker.task")

# Universal Anthropometric Palmar Ruler (adult 50th percentile metacarpal lengths in mm)
# Pairs: (0->5 Index MCP, 0->9 Middle MCP, 0->13 Ring MCP, 0->17 Pinky MCP)
PALM_BONE_INDICES = [(0, 5, 87.8), (0, 9, 91.8), (0, 13, 83.3), (0, 17, 78.9)]

# Joint confidence weights for linear perspective translation solve (rigid palm > fingertips)
JOINT_WEIGHTS = np.array([
    2.5,                 # 0: wrist (anchor)
    1.8, 1.4, 1.0, 0.8,  # 1-4: thumb
    2.2, 1.2, 0.9, 0.7,  # 5-8: index
    2.2, 1.2, 0.9, 0.7,  # 9-12: middle
    2.0, 1.1, 0.8, 0.7,  # 13-16: ring
    2.0, 1.1, 0.8, 0.7,  # 17-20: pinky
], dtype=np.float64)

M_CV2GL = np.diag([1.0, -1.0, -1.0])


class MonocularHandSolver:
    """
    Blind 2D-to-3D monocular hand pose estimator using MediaPipe HandLandmarker
    + Multi-Bone Anthropometric Ruler + Huber-IRLS Linear Perspective Lifting.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        min_detection_confidence: float = 0.25,
        min_tracking_confidence: float = 0.25,
        use_learned_lifter: bool = True,
    ):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"MediaPipe HandLandmarker model not found: {model_path}")
        self.model_path = model_path
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.learned_lifter = None
        if use_learned_lifter:
            try:
                from src.pose_extraction.learned_3d_lifter import DEFAULT_CHECKPOINT_PATH, LearnedMonocularLifter
                if os.path.isfile(DEFAULT_CHECKPOINT_PATH):
                    self.learned_lifter = LearnedMonocularLifter(DEFAULT_CHECKPOINT_PATH)
            except Exception:
                self.learned_lifter = None

    @staticmethod
    def _calibrate_local_hand_mm(lm_world_m: np.ndarray) -> np.ndarray:
        """
        Centers MediaPipe's camera-oriented 3D world landmarks at the wrist (joint 0)
        and scales them using the median ratio across all 4 rigid palmar metacarpals.
        """
        ratios = []
        for a, b, target_mm in PALM_BONE_INDICES:
            d = float(np.linalg.norm(lm_world_m[b] - lm_world_m[a]))
            if d > 1e-4:
                ratios.append(target_mm / d)
        scale = float(np.median(ratios)) if ratios else 1000.0
        # Clamp scale to physically plausible range [800, 1300] mm/m
        scale = float(np.clip(scale, 800.0, 1300.0))
        return (lm_world_m - lm_world_m[0]) * scale

    @staticmethod
    def _solve_linear_perspective_translation(
        pts_local_mm: np.ndarray,
        lm_2d_px: np.ndarray,
        K: np.ndarray,
    ) -> np.ndarray:
        """
        Solves the exact 42x3 linear perspective system for wrist translation t = [tx, ty, tz]
        using Huber-IRLS (3 iterations) so occluded fingertips cannot corrupt depth tz.

        For each joint j with normalized camera ray (u_n, v_n):
            tx - u_n * tz = u_n * dz_j - dx_j
            ty - v_n * tz = v_n * dz_j - dy_j
        """
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        u_n = (lm_2d_px[:, 0] - cx) / fx
        v_n = (lm_2d_px[:, 1] - cy) / fy

        dx = pts_local_mm[:, 0]
        dy = pts_local_mm[:, 1]
        dz = pts_local_mm[:, 2]

        # Build 42x3 design matrix A and 42-vector b
        A = np.zeros((42, 3), dtype=np.float64)
        b = np.zeros(42, dtype=np.float64)
        w = np.zeros(42, dtype=np.float64)

        for j in range(21):
            A[2 * j, 0] = 1.0
            A[2 * j, 2] = -u_n[j]
            b[2 * j] = u_n[j] * dz[j] - dx[j]
            w[2 * j] = JOINT_WEIGHTS[j]

            A[2 * j + 1, 1] = 1.0
            A[2 * j + 1, 2] = -v_n[j]
            b[2 * j + 1] = v_n[j] * dz[j] - dy[j]
            w[2 * j + 1] = JOINT_WEIGHTS[j]

        # Weighted Huber-IRLS (3 iterations)
        t = np.array([0.0, 0.0, 900.0], dtype=np.float64)
        delta = 12.0  # mm in normalized-ray-projected residual
        w_cur = w.copy()
        for _ in range(3):
            sw = np.sqrt(w_cur)
            Aw = A * sw[:, None]
            bw = b * sw
            sol, _, _, _ = np.linalg.lstsq(Aw, bw, rcond=None)
            t = sol
            resid = np.abs(A @ t - b)
            huber = np.where(resid <= delta, 1.0, delta / np.maximum(resid, 1e-6))
            w_cur = w * huber

        # Sanity clamp on depth tz (physical tabletop range: 250 mm to 2200 mm)
        t[2] = float(np.clip(t[2], 250.0, 2200.0))
        # Re-anchor tx, ty strictly on wrist ray at solved depth tz for crisp 2D alignment
        t[0] = 0.5 * t[0] + 0.5 * (u_n[0] * t[2])
        t[1] = 0.5 * t[1] + 0.5 * (v_n[0] * t[2])
        return t

    def _lift_to_camera_3d_mm(
        self,
        lm_2d_px: np.ndarray,
        lm_world_m: np.ndarray,
        K: np.ndarray,
    ) -> np.ndarray:
        """
        Lifts 21 MediaPipe landmarks into metric camera-space 3D (mm) using:
        1. Multi-bone anthropometric calibration (preserving MediaPipe's camera-aligned 3D frame).
        2. Huber-IRLS linear perspective translation solve (zero PnP rotation flip).
        3. Gentle pinhole-ray snapping (60% ray-projected XY + 40% local kinematic XY)
           so every joint stays visually locked to the 2D hand while preserving 3D depth.
        """
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        if self.learned_lifter is not None:
            return self.learned_lifter.predict_camera_3d_mm(lm_2d_px, lm_world_m, fx, fy, cx, cy)

        pts_local_mm = self._calibrate_local_hand_mm(lm_world_m)
        t_wrist = self._solve_linear_perspective_translation(pts_local_mm, lm_2d_px, K)
        pts_cam_mm = pts_local_mm + t_wrist.reshape(1, 3)

        z_j = np.clip(pts_cam_mm[:, 2], 200.0, 2500.0)
        x_ray = (lm_2d_px[:, 0] - cx) * z_j / fx
        y_ray = (lm_2d_px[:, 1] - cy) * z_j / fy

        # Blend toward exact 2D image ray to tighten 2D-to-3D correspondence
        pts_cam_mm[:, 0] = 0.65 * x_ray + 0.35 * pts_cam_mm[:, 0]
        pts_cam_mm[:, 1] = 0.65 * y_ray + 0.35 * pts_cam_mm[:, 1]
        pts_cam_mm[:, 2] = z_j
        return pts_cam_mm

    def _lift_hand_track(
        self,
        raw_2d_px: List[Optional[np.ndarray]],
        raw_world_m: List[Optional[np.ndarray]],
        raw_2d_norm: List[Optional[np.ndarray]],
        K: np.ndarray,
        is_left: bool = False,
    ) -> tuple:
        """
        Lifts a single hand's per-frame detections into smooth 3D camera coordinates (mm):
          1. Uses batched temporal lifting (`predict_sequence_camera_3d_mm`) over contiguous spans
             when a trained lifter checkpoint is loaded, or falls back to Huber-IRLS perspective lifting.
          2. Interpolates internal detection gaps (<= 10 frames).
          3. Applies rolling-median wrist-Z despiking + Savitzky-Golay smoothing.
        """
        n_frames = len(raw_2d_px)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        # 0. Fixed-camera scale filter: reject microscopic corner false positives (< 40% of median 2D palm span)
        spans_2d = []
        for p2 in raw_2d_norm:
            if p2 is not None:
                spans_2d.append(float(np.linalg.norm(p2[9] - p2[0])))
        if len(spans_2d) >= 10:
            med_span = float(np.median(spans_2d))
            for idx in range(n_frames):
                if raw_2d_norm[idx] is not None:
                    sp = float(np.linalg.norm(raw_2d_norm[idx][9] - raw_2d_norm[idx][0]))
                    if sp < 0.40 * med_span:
                        raw_2d_px[idx] = None
                        raw_world_m[idx] = None
                        raw_2d_norm[idx] = None

        raw_3d_cam: List[Optional[np.ndarray]] = [None] * n_frames

        if self.learned_lifter is not None:
            # Lift contiguous detected spans using full temporal context window
            i = 0
            while i < n_frames:
                if raw_2d_px[i] is None:
                    i += 1
                    continue
                j = i
                while j < n_frames and raw_2d_px[j] is not None:
                    j += 1
                seq_2d = np.stack(raw_2d_px[i:j], axis=0)
                seq_w = np.stack(raw_world_m[i:j], axis=0)
                pred_span = self.learned_lifter.predict_sequence_camera_3d_mm(
                    seq_2d, seq_w, fx, fy, cx, cy, is_left=is_left
                )
                for k_off in range(j - i):
                    raw_3d_cam[i + k_off] = pred_span[k_off]
                i = j
        else:
            for idx in range(n_frames):
                if raw_2d_px[idx] is not None:
                    raw_3d_cam[idx] = self._lift_to_camera_3d_mm(raw_2d_px[idx], raw_world_m[idx], K)

        # 0b. Fixed-camera depth band + STRICT invariant anthropometric hand size (zero shrinking)
        valid_3d_all = [pts for pts in raw_3d_cam if pts is not None]
        if len(valid_3d_all) >= 5:
            z_med_clip = float(np.median([pts[0, 2] for pts in valid_3d_all]))
            palm_lens = [float(np.linalg.norm(pts[9] - pts[0])) for pts in valid_3d_all]
            palm_med = float(np.clip(np.median(palm_lens), 80.0, 96.0))

            for idx in range(n_frames):
                pts = raw_3d_cam[idx]
                if pts is None:
                    continue
                # Reject collapsed partial detections (< 25 mm palm) right before hand disappears
                cur_palm_raw = float(np.linalg.norm(pts[9] - pts[0]))
                if cur_palm_raw < 25.0:
                    raw_3d_cam[idx] = None
                    raw_2d_norm[idx] = None
                    continue

                # Clamp wrist depth to fixed-camera tabletop band [Z_med - 160, Z_med + 160] mm
                z0_raw = float(pts[0, 2])
                z0_clamped = float(np.clip(z0_raw, z_med_clip - 160.0, z_med_clip + 160.0))
                if abs(z0_clamped - z0_raw) > 1e-3 and z0_raw > 50.0:
                    ratio = z0_clamped / z0_raw
                    pts = pts.copy()
                    pts[:, 2] += (z0_clamped - z0_raw)
                    pts[:, 0] *= ratio
                    pts[:, 1] *= ratio

                # Strictly lock local hand size to exact clip-invariant adult palm length (zero shrinking!)
                cur_palm = float(np.linalg.norm(pts[9] - pts[0]))
                if cur_palm > 5.0:
                    scale_ratio = palm_med / cur_palm
                    if abs(scale_ratio - 1.0) > 1e-3:
                        pts = pts.copy()
                        wrist = pts[0:1].copy()
                        pts = wrist + (pts - wrist) * scale_ratio
                raw_3d_cam[idx] = pts

        # 0c. Anti-Teleportation 3D spike filter (reject single-frame jumps > 40 mm from both neighbors)
        valid_3d_idx = [i for i, pts in enumerate(raw_3d_cam) if pts is not None]
        for k in range(1, len(valid_3d_idx) - 1):
            ip, ic, inx = valid_3d_idx[k - 1], valid_3d_idx[k], valid_3d_idx[k + 1]
            if raw_3d_cam[ip] is None or raw_3d_cam[ic] is None or raw_3d_cam[inx] is None:
                continue
            if ic - ip <= 3 and inx - ic <= 3:
                d_prev = float(np.linalg.norm(raw_3d_cam[ic][0] - raw_3d_cam[ip][0]))
                d_next = float(np.linalg.norm(raw_3d_cam[ic][0] - raw_3d_cam[inx][0]))
                d_span = float(np.linalg.norm(raw_3d_cam[inx][0] - raw_3d_cam[ip][0]))
                if d_prev > 40.0 and d_next > 40.0 and d_span < 45.0:
                    raw_3d_cam[ic] = None
                    raw_2d_norm[ic] = None

        # 1. Interpolate internal occlusion gaps (<= 45 frames, ~1.5s)
        valid_indices = [i for i, pts in enumerate(raw_3d_cam) if pts is not None]
        interp_3d = list(raw_3d_cam)
        interp_2d = list(raw_2d_norm)

        for idx_k in range(len(valid_indices) - 1):
            a = valid_indices[idx_k]
            b = valid_indices[idx_k + 1]
            gap = b - a
            if 1 < gap <= 45:
                for t in range(a + 1, b):
                    alpha = (t - a) / float(gap)
                    interp_3d[t] = (1.0 - alpha) * raw_3d_cam[a] + alpha * raw_3d_cam[b]
                    interp_2d[t] = (1.0 - alpha) * raw_2d_norm[a] + alpha * raw_2d_norm[b]

        # 2. Temporal depth despiking + Savitzky-Golay on continuous spans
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
            span_len = j - i
            if span_len >= 7:
                arr3 = np.stack(interp_3d[i:j], axis=0)
                arr2 = np.stack(interp_2d[i:j], axis=0)

                z_wrist_raw = arr3[:, 0, 2].copy()
                z_wrist_med = medfilt(z_wrist_raw, kernel_size=5)
                z_delta = z_wrist_med - z_wrist_raw
                arr3[:, :, 2] += z_delta[:, None]
                z_ratio = np.clip(z_wrist_med / np.maximum(z_wrist_raw, 100.0), 0.75, 1.25)
                arr3[:, :, 0] *= z_ratio[:, None]
                arr3[:, :, 1] *= z_ratio[:, None]

                win = min(7, span_len if span_len % 2 == 1 else span_len - 1)
                if win >= 5:
                    for joint_idx in range(21):
                        for axis in range(3):
                            arr3[:, joint_idx, axis] = savgol_filter(arr3[:, joint_idx, axis], win, 2)
                        for axis in range(2):
                            arr2[:, joint_idx, axis] = savgol_filter(arr2[:, joint_idx, axis], win, 2)

                for k_off in range(span_len):
                    smooth_3d[i + k_off] = arr3[k_off]
                    smooth_2d[i + k_off] = arr2[k_off]
            i = j

        return smooth_3d, smooth_2d, len(valid_indices)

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
        """
        Runs the blind 2D->3D bimanual hand solver on every frame of `video_path`.
        Optionally enforces the live SDF Non-Penetration Contact Barrier (`SDF >= sdf_clearance_mm`)
        against per-frame workpiece 6-DoF poses.
        """
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        base_options = mp_python.BaseOptions(model_asset_path=self.model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=max(1, min(2, int(num_hands))),
            min_hand_detection_confidence=min(self.min_detection_confidence, 0.12),
            min_hand_presence_confidence=min(self.min_detection_confidence, 0.12),
            min_tracking_confidence=min(self.min_tracking_confidence, 0.12),
        )
        # Secondary 180-deg overhead fallback detector for tabletop videos where hands enter upside-down
        options_rot = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=self.model_path),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=max(1, min(2, int(num_hands))),
            min_hand_detection_confidence=0.15,
            min_hand_presence_confidence=0.15,
            min_tracking_confidence=0.15,
        )

        rh_2d_px: List[Optional[np.ndarray]] = []
        rh_world_m: List[Optional[np.ndarray]] = []
        rh_2d_norm: List[Optional[np.ndarray]] = []

        lh_2d_px: List[Optional[np.ndarray]] = []
        lh_world_m: List[Optional[np.ndarray]] = []
        lh_2d_norm: List[Optional[np.ndarray]] = []

        fps_vid = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        frame_idx_mp = 0
        last_rh_center: Optional[np.ndarray] = None
        last_lh_center: Optional[np.ndarray] = None

        with (
            mp_vision.HandLandmarker.create_from_options(options) as detector,
            mp_vision.HandLandmarker.create_from_options(options_rot) as detector_rot,
        ):
            while True:
                ret, bgr = cap.read()
                if not ret or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int(round(frame_idx_mp * 1000.0 / fps_vid))
                frame_idx_mp += 1
                res = detector.detect_for_video(mp_img, ts_ms)

                # Collect deduplicated candidates from normal + 180-deg overhead fallback
                candidates: List[tuple] = []

                def _collect_candidates(det_res, rotated_180: bool = False):
                    if not (det_res.hand_landmarks and det_res.hand_world_landmarks):
                        return
                    for h_idx in range(len(det_res.hand_landmarks)):
                        lm2 = det_res.hand_landmarks[h_idx]
                        lm3 = det_res.hand_world_landmarks[h_idx]
                        if rotated_180:
                            pts_2d_norm = np.array([[1.0 - p.x, 1.0 - p.y] for p in lm2], dtype=np.float64)
                            pts_world_m = np.array([[-p.x, -p.y, p.z] for p in lm3], dtype=np.float64)
                        else:
                            pts_2d_norm = np.array([[p.x, p.y] for p in lm2], dtype=np.float64)
                            pts_world_m = np.array([[p.x, p.y, p.z] for p in lm3], dtype=np.float64)

                        center_2d = pts_2d_norm.mean(axis=0)
                        wrist_2d = pts_2d_norm[0]
                        # Law B (Hard Non-Superposition): never stack two detections on the same hand
                        if any(
                            float(np.linalg.norm(center_2d - c[3])) < 0.14
                            or float(np.linalg.norm(wrist_2d - c[2][0])) < 0.10
                            for c in candidates
                        ):
                            continue

                        pts_2d_px = np.column_stack([pts_2d_norm[:, 0] * w, pts_2d_norm[:, 1] * h])
                        label = "Right"
                        if det_res.handedness and h_idx < len(det_res.handedness) and det_res.handedness[h_idx]:
                            raw_lbl = det_res.handedness[h_idx][0].category_name
                            label = "Left" if raw_lbl == "Right" else "Right"
                        candidates.append((pts_2d_px, pts_world_m, pts_2d_norm, center_2d, label))

                _collect_candidates(res, rotated_180=False)
                if num_hands == 2 and len(candidates) < 2:
                    rgb_180 = np.ascontiguousarray(cv2.rotate(rgb, cv2.ROTATE_180))
                    res_180 = detector_rot.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_180))
                    _collect_candidates(res_180, rotated_180=True)

                # Law A (Hard First-Person Egocentric POV Chirality: u_LH < u_RH, zero Left<->Right swaps)
                # + Law C (Anti-Teleportation 2D jump gate: reject single-frame jumps > 0.16 screen width)
                cur_rh = None
                cur_lh = None
                if num_hands == 1:
                    if candidates:
                        cur_rh = candidates[0][:3]
                elif len(candidates) >= 2:
                    # Strictly order by wrist horizontal coordinate u: left-most is ALWAYS LH, right-most is ALWAYS RH
                    c_sorted = sorted(candidates[:2], key=lambda c: float(c[2][0, 0]))
                    c_left, c_right = c_sorted[0], c_sorted[1]
                    # Reject if both wrists are somehow still too close horizontally (< 0.06)
                    if float(np.linalg.norm(c_right[2][0] - c_left[2][0])) >= 0.10:
                        if last_lh_center is None or float(np.linalg.norm(c_left[3] - last_lh_center)) <= 0.22:
                            cur_lh = c_left[:3]
                            last_lh_center = c_left[3]
                        if last_rh_center is None or float(np.linalg.norm(c_right[3] - last_rh_center)) <= 0.22:
                            cur_rh = c_right[:3]
                            last_rh_center = c_right[3]
                    else:
                        # Single hand with duplicate -> assign strictly by screen half
                        c0 = c_sorted[0]
                        if float(c0[2][0, 0]) < 0.50:
                            cur_lh = c0[:3]
                            last_lh_center = c0[3]
                        else:
                            cur_rh = c0[:3]
                            last_rh_center = c0[3]
                elif len(candidates) == 1:
                    c0 = candidates[0]
                    wrist_u = float(c0[2][0, 0])
                    if wrist_u < 0.44:
                        # Strictly left side of egocentric view -> LH only
                        if last_lh_center is None or float(np.linalg.norm(c0[3] - last_lh_center)) <= 0.22:
                            cur_lh = c0[:3]
                            last_lh_center = c0[3]
                    elif wrist_u > 0.56:
                        # Strictly right side of egocentric view -> RH only
                        if last_rh_center is None or float(np.linalg.norm(c0[3] - last_rh_center)) <= 0.22:
                            cur_rh = c0[:3]
                            last_rh_center = c0[3]
                    else:
                        # Narrow center zone [0.44, 0.56]: assign only to nearest continuous track (<= 0.14)
                        d_rh = float(np.linalg.norm(c0[3] - last_rh_center)) if last_rh_center is not None else 9.9
                        d_lh = float(np.linalg.norm(c0[3] - last_lh_center)) if last_lh_center is not None else 9.9
                        if d_rh <= d_lh and d_rh <= 0.14:
                            cur_rh = c0[:3]
                            last_rh_center = c0[3]
                        elif d_lh < d_rh and d_lh <= 0.14:
                            cur_lh = c0[:3]
                            last_lh_center = c0[3]
                        elif wrist_u >= 0.50:
                            cur_rh = c0[:3]
                            last_rh_center = c0[3]
                        else:
                            cur_lh = c0[:3]
                            last_lh_center = c0[3]

                if cur_rh is not None:
                    rh_2d_px.append(cur_rh[0])
                    rh_world_m.append(cur_rh[1])
                    rh_2d_norm.append(cur_rh[2])
                else:
                    rh_2d_px.append(None)
                    rh_world_m.append(None)
                    rh_2d_norm.append(None)

                if cur_lh is not None:
                    lh_2d_px.append(cur_lh[0])
                    lh_world_m.append(cur_lh[1])
                    lh_2d_norm.append(cur_lh[2])
                else:
                    lh_2d_px.append(None)
                    lh_world_m.append(None)
                    lh_2d_norm.append(None)

        cap.release()
        n_frames = len(rh_2d_px)

        rh_smooth_3d, rh_smooth_2d, rh_det_count = self._lift_hand_track(
            rh_2d_px, rh_world_m, rh_2d_norm, K, is_left=False
        )
        lh_smooth_3d, lh_smooth_2d, lh_det_count = self._lift_hand_track(
            lh_2d_px, lh_world_m, lh_2d_norm, K, is_left=True
        )

        # Laws 3 & 4: Rigid bone lengths + anatomical joint limits + wrist angular velocity limit (<= 10 rad/s)
        from src.physics_sanitizer.kinematic_physics_constraints import (
            enforce_rigid_bone_lengths_and_joint_limits,
            enforce_wrist_angular_velocity_limit,
        )
        rh_smooth_3d = enforce_rigid_bone_lengths_and_joint_limits(rh_smooth_3d)
        rh_smooth_3d = enforce_wrist_angular_velocity_limit(rh_smooth_3d, fps=fps_vid, max_omega_rad_s=10.0)
        lh_smooth_3d = enforce_rigid_bone_lengths_and_joint_limits(lh_smooth_3d)
        lh_smooth_3d = enforce_wrist_angular_velocity_limit(lh_smooth_3d, fps=fps_vid, max_omega_rad_s=10.0)

        # Inter-Hand Non-Penetration Invariant (LH ∩ RH = empty, >= 12 mm minimum separation)
        min_interhand_mm = 12.0
        for idx in range(n_frames):
            rh_p = rh_smooth_3d[idx]
            lh_p = lh_smooth_3d[idx]
            if rh_p is None or lh_p is None:
                continue
            diff_mat = rh_p[:, None, :] - lh_p[None, :, :]
            dists = np.linalg.norm(diff_mat, axis=-1)
            min_d = float(np.min(dists))
            if min_d < min_interhand_mm:
                palm_vec = rh_p[9] - lh_p[9]
                v_norm = float(np.linalg.norm(palm_vec))
                sep_dir = (palm_vec / v_norm) if v_norm > 1e-3 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                push = 0.5 * (min_interhand_mm - min_d + 1.0)
                rh_smooth_3d[idx] = rh_p + sep_dir[None, :] * push
                lh_smooth_3d[idx] = lh_p - sep_dir[None, :] * push

        origin = np.zeros(3, dtype=np.float64) if origin_wp_cam_mm is None else np.asarray(origin_wp_cam_mm, dtype=np.float64)
        zeros_3d = [[0.0, 0.0, 0.0] for _ in range(21)]
        zeros_2d = [[-1.0, -1.0] for _ in range(21)]

        # Optional live SDF Non-Penetration Contact Barrier
        use_sdf = workpiece_poses is not None and workpiece_half_extents_mm is not None
        if use_sdf:
            from scipy.spatial.transform import Rotation as Rot
            from src.physics_sanitizer.sdf import project_joints_outside_box_sdf
            he_arr = np.asarray(workpiece_half_extents_mm, dtype=np.float64)
        max_pen_before = 0.0
        max_pen_after = 0.0
        projected_total = 0

        def _format_track(smooth_3d_list, smooth_2d_list):
            nonlocal max_pen_before, max_pen_after, projected_total
            out_3d: List[List[List[float]]] = []
            out_2d: List[List[List[float]]] = []
            for idx in range(n_frames):
                if smooth_3d_list[idx] is not None:
                    pts_three = (smooth_3d_list[idx] - origin) @ M_CV2GL.T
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
                    out_3d.append(np.round(pts_three, 2).tolist())
                    out_2d.append(np.round(smooth_2d_list[idx], 5).tolist())
                else:
                    out_3d.append(zeros_3d)
                    out_2d.append(zeros_2d)
            return out_3d, out_2d

        rh_out_3d, rh_out_2d = _format_track(rh_smooth_3d, rh_smooth_2d)
        lh_out_3d, lh_out_2d = _format_track(lh_smooth_3d, lh_smooth_2d)

        return {
            "n_frames": n_frames,
            "width": w,
            "height": h,
            "detected_frames": int(rh_det_count),
            "tracked_frames": int(sum(1 for x in rh_smooth_3d if x is not None)),
            "lh_detected_frames": int(lh_det_count),
            "lh_tracked_frames": int(sum(1 for x in lh_smooth_3d if x is not None)),
            "rh_joints_3d": rh_out_3d,
            "rh_joints_2d": rh_out_2d,
            "lh_joints_3d": lh_out_3d,
            "lh_joints_2d": lh_out_2d,
            "sdf_audit": {
                "enabled": use_sdf,
                "max_penetration_before_mm": round(max_pen_before, 3),
                "max_penetration_after_mm": round(max_pen_after, 3),
                "projected_joints_total": int(projected_total),
            },
        }


def evaluate_against_mocap(
    solver_3d: List[List[List[float]]],
    solver_2d: List[List[List[float]]],
    mocap_3d: List[List[List[float]]],
    mocap_2d: List[List[List[float]]],
    img_w: int = 640,
    img_h: int = 480,
) -> Dict:
    """
    Computes exact per-frame and sequence-level error metrics between blind Vision Solver
    and MoCap Ground Truth:
      - Absolute 3D MPJPE (mm)
      - Root-Relative (Wrist-Aligned) 3D MPJPE (mm)
      - 2D Reprojection Error (px)
    """
    n = min(len(solver_3d), len(mocap_3d))
    per_frame = []
    abs_errs = []
    rel_errs = []
    px_errs = []
    mocap_active = 0
    both_active = 0

    for i in range(n):
        m3 = np.asarray(mocap_3d[i], dtype=np.float64)
        s3 = np.asarray(solver_3d[i], dtype=np.float64)
        m2 = np.asarray(mocap_2d[i], dtype=np.float64)
        s2 = np.asarray(solver_2d[i], dtype=np.float64)

        m_valid = np.any(np.abs(m3) > 1e-3)
        s_valid = np.any(np.abs(s3) > 1e-3)

        if m_valid:
            mocap_active += 1

        if m_valid and s_valid:
            both_active += 1
            mpjpe_abs = float(np.mean(np.linalg.norm(s3 - m3, axis=1)))
            s3_rel = s3 - s3[0:1]
            m3_rel = m3 - m3[0:1]
            mpjpe_rel = float(np.mean(np.linalg.norm(s3_rel - m3_rel, axis=1)))
            s2_px = np.column_stack([s2[:, 0] * img_w, s2[:, 1] * img_h])
            m2_px = np.column_stack([m2[:, 0] * img_w, m2[:, 1] * img_h])
            err_2d = float(np.mean(np.linalg.norm(s2_px - m2_px, axis=1)))

            abs_errs.append(mpjpe_abs)
            rel_errs.append(mpjpe_rel)
            px_errs.append(err_2d)
            per_frame.append({
                "mpjpe_3d_mm": round(mpjpe_abs, 2),
                "root_rel_mpjpe_mm": round(mpjpe_rel, 2),
                "error_2d_px": round(err_2d, 2),
            })
        else:
            per_frame.append({
                "mpjpe_3d_mm": None,
                "root_rel_mpjpe_mm": None,
                "error_2d_px": None,
            })

    return {
        "solver_name": "Praxis Blind Monocular Solver v2 (MediaPipe + Huber-IRLS Linear Perspective + SavGol)",
        "mocap_active_frames": mocap_active,
        "tracked_overlap_frames": both_active,
        "detection_rate_pct": round(100.0 * both_active / max(mocap_active, 1), 1),
        "mean_mpjpe_3d_mm": round(float(np.mean(abs_errs)), 2) if abs_errs else None,
        "median_mpjpe_3d_mm": round(float(np.median(abs_errs)), 2) if abs_errs else None,
        "mean_root_rel_mpjpe_mm": round(float(np.mean(rel_errs)), 2) if rel_errs else None,
        "mean_error_2d_px": round(float(np.mean(px_errs)), 2) if px_errs else None,
        "per_frame": per_frame,
    }
