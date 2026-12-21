"""
Dense 30 FPS 2D Object Tracker (`src/pose_extraction/dense_object_tracker_2d.py`).

Refines sparse keyframe `bbox_2d` detections (from Opsis Florence-2 / Gemini Vision)
into smooth, dense frame-by-frame 2D trajectories using Lucas-Kanade sparse optical
flow (`cv2.calcOpticalFlowPyrLK`) with forward-backward consistency and bidirectional
keyframe anchoring.

Runs fast on CPU (~100-200 FPS) with zero extra model downloads, eliminating linear-
interpolation lag whenever an object moves between 1-second Florence-2 keyframes.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def _detect_keyframe_indices(tr: List[Dict]) -> List[int]:
    """
    Identifies true anchor keyframes where `bbox_2d` changed slope (i.e. Florence-2
    keyframe detections rather than linearly interpolated intermediate frames).
    """
    vis_indices = [
        i for i, st in enumerate(tr)
        if isinstance(st, dict) and st.get("visible") and isinstance(st.get("bbox_2d"), list) and len(st["bbox_2d"]) == 4
    ]
    if len(vis_indices) <= 2:
        return vis_indices

    kfs = [vis_indices[0]]
    for idx_pos in range(1, len(vis_indices) - 1):
        i_prev = vis_indices[idx_pos - 1]
        i_cur = vis_indices[idx_pos]
        i_next = vis_indices[idx_pos + 1]
        if i_cur - i_prev > 1 or i_next - i_cur > 1:
            kfs.append(i_cur)
            continue
        b_prev = np.asarray(tr[i_prev]["bbox_2d"], dtype=np.float64)
        b_cur = np.asarray(tr[i_cur]["bbox_2d"], dtype=np.float64)
        b_next = np.asarray(tr[i_next]["bbox_2d"], dtype=np.float64)
        # Second derivative > 1e-4 indicates a keyframe corner (non-linear change)
        accel = float(np.max(np.abs((b_next - b_cur) - (b_cur - b_prev))))
        if accel > 1e-4:
            kfs.append(i_cur)
    kfs.append(vis_indices[-1])
    return sorted(set(kfs))


def track_dense_bboxes_optical_flow(
    video_path: str,
    scene_objects: List[Dict],
    max_flow_stride: int = 2,
) -> Dict[str, int]:
    """
    Refines `scene_objects[k]["trajectory_6dof"][i]["bbox_2d"]` in-place using dense
    Lucas-Kanade optical flow anchored to Opsis keyframes, and also records per-frame
    in-plane 2D visual rotation delta (`flow_rot_deg`) for freely rotating/rolling objects.

    Returns a summary dict with tracked object and frame counts.
    """
    if not video_path or not os.path.isfile(video_path) or not scene_objects:
        return {"tracked_objects": 0, "refined_frames": 0}

    # Collect active frame ranges for all objects that have bbox_2d trajectories
    obj_plans: List[Tuple[int, List[int], int, int]] = []
    min_f, max_f = 10**9, -1
    for k_obj, obj in enumerate(scene_objects):
        tr = obj.get("trajectory_6dof")
        if not isinstance(tr, list) or len(tr) < 4:
            continue
        kfs = _detect_keyframe_indices(tr)
        if len(kfs) < 2:
            continue
        obj_plans.append((k_obj, kfs, kfs[0], kfs[-1]))
        min_f = min(min_f, kfs[0])
        max_f = max(max_f, kfs[-1])

    if not obj_plans:
        return {"tracked_objects": 0, "refined_frames": 0}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"tracked_objects": 0, "refined_frames": 0}

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    # Downscale grayscale frames for fast optical flow (~320px width)
    scale = min(1.0, 320.0 / float(max(w, 1)))
    sw, sh = max(64, int(round(w * scale))), max(48, int(round(h * scale)))

    # Read grayscale frames once in a single sequential pass (fast!)
    gray_frames: Dict[int, np.ndarray] = {}
    f_idx = 0
    while f_idx <= max_f:
        ok, frame = cap.read()
        if not ok:
            break
        if f_idx >= min_f and (f_idx % max_flow_stride == 0 or f_idx == max_f):
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if scale < 1.0:
                g = cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA)
            gray_frames[f_idx] = g
        f_idx += 1
    cap.release()

    if len(gray_frames) < 2:
        return {"tracked_objects": 0, "refined_frames": 0}

    lk_params = dict(
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
    )

    refined_total = 0
    for k_obj, kfs, f_start, f_end in obj_plans:
        tr = scene_objects[k_obj]["trajectory_6dof"]
        # Track between each consecutive pair of keyframes [kf_a, kf_b]
        for seg_idx in range(len(kfs) - 1):
            kf_a = kfs[seg_idx]
            kf_b = kfs[seg_idx + 1]
            span = kf_b - kf_a
            if span <= max_flow_stride or span > 150:
                continue
            b_a = np.asarray(tr[kf_a]["bbox_2d"], dtype=np.float64)
            b_b = np.asarray(tr[kf_b]["bbox_2d"], dtype=np.float64)

            # Snap to nearest available gray frame
            sample_fs = [f for f in range(kf_a, kf_b + 1) if f in gray_frames]
            if len(sample_fs) < 3:
                continue

            # Forward LK optical flow from kf_a inside the object bbox
            cur_box = b_a.copy()
            fwd_boxes: Dict[int, np.ndarray] = {sample_fs[0]: cur_box.copy()}
            rot_deltas: Dict[int, float] = {sample_fs[0]: 0.0}

            for j in range(len(sample_fs) - 1):
                fa, fb = sample_fs[j], sample_fs[j + 1]
                ga, gb = gray_frames[fa], gray_frames[fb]
                x1 = int(np.clip(cur_box[0] * sw, 2, sw - 4))
                y1 = int(np.clip(cur_box[1] * sh, 2, sh - 4))
                x2 = int(np.clip(cur_box[2] * sw, x1 + 4, sw - 2))
                y2 = int(np.clip(cur_box[3] * sh, y1 + 4, sh - 2))

                roi = ga[y1:y2, x1:x2]
                pts0 = cv2.goodFeaturesToTrack(roi, maxCorners=28, qualityLevel=0.05, minDistance=4)
                d_norm = np.zeros(2, dtype=np.float64)
                d_rot_deg = 0.0

                if pts0 is not None and len(pts0) >= 4:
                    pts0_full = pts0 + np.array([[[float(x1), float(y1)]]], dtype=np.float32)
                    pts1, st_f, _ = cv2.calcOpticalFlowPyrLK(ga, gb, pts0_full, None, **lk_params)
                    if pts1 is not None and st_f is not None:
                        # Forward-backward check for outlier rejection
                        pts0_back, st_b, _ = cv2.calcOpticalFlowPyrLK(gb, ga, pts1, None, **lk_params)
                        good = (st_f.ravel() == 1) & (st_b.ravel() == 1)
                        if pts0_back is not None:
                            fb_err = np.linalg.norm((pts0_full - pts0_back).reshape(-1, 2), axis=1)
                            good &= (fb_err < 1.8)
                        if int(np.sum(good)) >= 3:
                            p0 = pts0_full.reshape(-1, 2)[good]
                            p1 = pts1.reshape(-1, 2)[good]
                            med_d = np.median(p1 - p0, axis=0)
                            d_norm = np.array([med_d[0] / float(sw), med_d[1] / float(sh)], dtype=np.float64)
                            # Estimate in-plane 2D rotation from rigid 2D affine fit
                            if len(p0) >= 4:
                                mat, _ = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.5)
                                if mat is not None:
                                    ang = float(np.degrees(np.arctan2(mat[1, 0], mat[0, 0])))
                                    if abs(ang) < 25.0:
                                        d_rot_deg = ang

                cur_box = np.array([
                    np.clip(cur_box[0] + d_norm[0], 0.0, 1.0),
                    np.clip(cur_box[1] + d_norm[1], 0.0, 1.0),
                    np.clip(cur_box[2] + d_norm[0], 0.0, 1.0),
                    np.clip(cur_box[3] + d_norm[1], 0.0, 1.0),
                ], dtype=np.float64)
                fwd_boxes[fb] = cur_box.copy()
                rot_deltas[fb] = d_rot_deg

            # Bidirectional drift correction: linearly distribute end-point drift so kf_b matches exactly
            end_f = sample_fs[-1]
            drift = b_b - fwd_boxes[end_f]
            for f_cur in range(kf_a + 1, kf_b):
                st = tr[f_cur]
                if not isinstance(st, dict) or not st.get("visible"):
                    continue
                # Find bracketing flow samples
                lo = max(s for s in sample_fs if s <= f_cur)
                hi = min(s for s in sample_fs if s >= f_cur)
                if lo == hi:
                    raw_b = fwd_boxes[lo]
                else:
                    a = (f_cur - lo) / float(hi - lo)
                    raw_b = (1.0 - a) * fwd_boxes[lo] + a * fwd_boxes[hi]
                t_frac = (f_cur - kf_a) / float(max(kf_b - kf_a, 1))
                corrected = np.clip(raw_b + t_frac * drift, 0.0, 1.0)
                # Ensure valid positive width/height
                if corrected[2] > corrected[0] + 0.005 and corrected[3] > corrected[1] + 0.005:
                    st["bbox_2d"] = [round(float(v), 4) for v in corrected]
                    if lo in rot_deltas and abs(rot_deltas[lo]) > 0.2:
                        st["flow_rot_deg"] = round(float(rot_deltas[lo]) / float(max_flow_stride), 3)
                    refined_total += 1

    return {"tracked_objects": len(obj_plans), "refined_frames": refined_total}
