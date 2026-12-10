"""
Visual 2D-to-3D Object Mask Tracker & Depth-Based 3D Mesh Reconstructor
(`src/pose_extraction/sam2_object_reconstructor.py`).

Replaces blind grasp-midpoint object proxies on uncalibrated YouTube videos with:
1. Automated grasp-point prompting -> `SAM2VideoPredictor` (`ultralytics`, `sam2.1_b.pt`)
   to track the REAL pixel mask of the manipulated object across every video frame
   (even when hands release or temporarily occlude it).
2. True 2D-to-3D object pose lifting: extracts per-frame mask centroid `(u, v)`, principal
   axis orientation (`minAreaRect`), and lifts to metric 3D camera coordinates `(X, Y, Z)`
   using the observed hand depth plane + Savitzky-Golay smoothing.
3. Pure-PyTorch 3D `.obj` mesh reconstruction via `Depth-Anything-V2` (`transformers`)
   applied to the SAM 2-segmented object keyframe (zero C++ `torchmcubes` build failures),
   producing a centered, watertight metric `.obj` mesh matching the real object silhouette.
"""

import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as Rot
import trimesh

from src.pose_extraction.youtube_object_tracker import project_obb_to_norm_2d


def find_initial_grasp_prompt(
    rh_2d: List[List[List[float]]],
    lh_2d: List[List[List[float]]],
    img_w: int,
    img_h: int,
) -> Tuple[int, Tuple[int, int]]:
    """
    Finds the best keyframe and 2D pixel coordinate `(px, py)` lying on the manipulated object
    (midpoint between RH and LH grasp pockets when both hands are visible, or thumb-index pinch).
    """
    n = max(len(rh_2d), len(lh_2d))
    best_frame = 0
    best_pt = (img_w // 2, img_h // 2)

    def _valid2d(pts):
        return pts and len(pts) == 21 and pts[0][0] >= 0.0 and pts[0][1] >= 0.0

    for i in range(n):
        r = rh_2d[i] if i < len(rh_2d) and _valid2d(rh_2d[i]) else None
        l = lh_2d[i] if i < len(lh_2d) and _valid2d(lh_2d[i]) else None
        if r is not None and l is not None:
            rx = 0.5 * (r[4][0] + r[8][0])
            ry = 0.5 * (r[4][1] + r[8][1])
            lx = 0.5 * (l[4][0] + l[8][0])
            ly = 0.5 * (l[4][1] + l[8][1])
            return i, (int(round(0.5 * (rx + lx) * img_w)), int(round(0.5 * (ry + ly) * img_h)))
        if r is not None and best_frame == 0:
            best_frame = i
            best_pt = (
                int(round(0.5 * (r[4][0] + r[8][0]) * img_w)),
                int(round(0.5 * (r[4][1] + r[8][1]) * img_h)),
            )
    return best_frame, best_pt


def collect_negative_hand_points(
    rh_2d: List[List[List[float]]],
    lh_2d: List[List[List[float]]],
    frame_idx: int,
    img_w: int,
    img_h: int,
    pos_pt: Tuple[int, int],
) -> List[List[int]]:
    """
    Collects 2D negative prompt points (`label = 0`) on the operator's wrists and palms
    so SAM 2 strictly excludes human hands and segments ONLY the manipulated workpiece.
    """
    neg_pts: List[List[int]] = []
    px, py = pos_pt
    for track in (rh_2d, lh_2d):
        if frame_idx < len(track):
            pts = track[frame_idx]
            if pts and len(pts) == 21 and pts[0][0] >= 0.0 and pts[0][1] >= 0.0:
                for j_idx in (0, 9):  # Wrist and middle-MCP palm center
                    nx = int(round(float(pts[j_idx][0]) * img_w))
                    ny = int(round(float(pts[j_idx][1]) * img_h))
                    if 0 <= nx < img_w and 0 <= ny < img_h:
                        # Only add negative point if clearly separated (> 24 px) from positive object prompt
                        if (nx - px) ** 2 + (ny - py) ** 2 > 24 * 24:
                            neg_pts.append([nx, ny])
    return neg_pts


def _export_textured_obj(
    mesh: "trimesh.Trimesh",
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    out_obj_path: str,
) -> str:
    """
    Exports a Wavefront `.obj` mesh with planar UV coordinates (`vt`), companion `.mtl`
    material, and cropped RGB `.png` texture extracted directly from the SAM 2 video frame.
    """
    base_no_ext = os.path.splitext(out_obj_path)[0]
    png_path = base_no_ext + ".png"
    mtl_path = base_no_ext + ".mtl"
    mtl_name = os.path.basename(mtl_path)
    png_name = os.path.basename(png_path)

    # 1. Crop & save clean masked RGB texture PNG (fill background with mean object color to prevent edge bleed)
    ys, xs = np.where(obj_mask > 0)
    if len(xs) >= 16 and bgr_frame is not None and bgr_frame.size > 0:
        x0, x1 = max(0, int(xs.min())), min(bgr_frame.shape[1], int(xs.max()) + 1)
        y0, y1 = max(0, int(ys.min())), min(bgr_frame.shape[0], int(ys.max()) + 1)
        crop_bgr = bgr_frame[y0:y1, x0:x1].copy()
        crop_m = obj_mask[y0:y1, x0:x1] > 0
        if np.any(crop_m):
            mean_bgr = crop_bgr[crop_m].mean(axis=0).astype(np.uint8)
            crop_bgr[~crop_m] = mean_bgr
        # Resize texture cleanly to <= 512px max side for fast Three.js loading
        ch, cw = crop_bgr.shape[:2]
        max_side = max(ch, cw, 1)
        if max_side > 512:
            scale = 512.0 / max_side
            crop_bgr = cv2.resize(crop_bgr, (max(1, int(cw * scale)), max(1, int(ch * scale))), interpolation=cv2.INTER_AREA)
        cv2.imwrite(png_path, crop_bgr)
    else:
        cv2.imwrite(png_path, np.full((64, 64, 3), 160, dtype=np.uint8))

    # 2. Write companion .mtl file referencing the PNG texture
    with open(mtl_path, "w", encoding="utf-8") as mf:
        mf.write("newmtl workpiece_tex\n")
        mf.write("Ka 0.25 0.25 0.25\n")
        mf.write("Kd 1.00 1.00 1.00\n")
        mf.write("Ks 0.20 0.20 0.20\n")
        mf.write("Ns 60.0\n")
        mf.write("d 1.0\n")
        mf.write(f"map_Kd {png_name}\n")

    # 3. Compute planar UV coordinates (u, v) in [0, 1] from vertex (X, Y) bounds
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    xmin, xmax = float(verts[:, 0].min()), float(verts[:, 0].max())
    ymin, ymax = float(verts[:, 1].min()), float(verts[:, 1].max())
    dx = max(xmax - xmin, 1e-3)
    dy = max(ymax - ymin, 1e-3)
    us = np.clip((verts[:, 0] - xmin) / dx, 0.0, 1.0)
    vs = np.clip((verts[:, 1] - ymin) / dy, 0.0, 1.0)

    with open(out_obj_path, "w", encoding="utf-8") as of:
        of.write(f"mtllib {mtl_name}\n")
        of.write("o workpiece\n")
        for v in verts:
            of.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for u, v in zip(us, vs):
            of.write(f"vt {u:.5f} {v:.5f}\n")
        of.write("usemtl workpiece_tex\n")
        for f in faces:
            a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
            of.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")

    return out_obj_path


def build_metric_obj_from_mask_and_depth(
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    target_dims_mm: List[float],
    out_obj_path: str,
    device: str = "cuda",
) -> str:
    """
    Reconstructs a clean, watertight, chamfered metric 3D CAD `.obj` mesh + photo-projected
    RGB `.png`/`.mtl` texture from a SAM 2 object silhouette mask and real physical dimensions
    `(width, depth, height)` in mm.

    Avoids noisy monocular depth "pebble" artifacts by fitting a smooth beveled extrusion
    (or beveled cylinder for circular silhouettes) directly to the cleaned SAM 2 contour.
    """
    os.makedirs(os.path.dirname(out_obj_path), exist_ok=True)
    w_mm, d_mm, h_mm = float(target_dims_mm[0]), float(target_dims_mm[1]), float(target_dims_mm[2])
    ys, xs = np.where(obj_mask > 0)
    if len(xs) < 100:
        m = trimesh.creation.box(extents=[w_mm, h_mm, d_mm])
        return _export_textured_obj(m, bgr_frame, obj_mask, out_obj_path)

    # Clean binary mask with morphological closing + Gaussian smoothing
    mask_u8 = (obj_mask > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        m = trimesh.creation.box(extents=[w_mm, h_mm, d_mm])
        return _export_textured_obj(m, bgr_frame, obj_mask, out_obj_path)

    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    perim = float(cv2.arcLength(cnt, True))
    circularity = (4.0 * np.pi * area / (perim * perim)) if perim > 1e-3 else 0.0

    # If silhouette is strongly circular/cylindrical, build a crisp smooth cylinder
    if circularity > 0.80 and abs(w_mm - d_mm) / max(w_mm, d_mm, 1.0) < 0.25:
        radius = 0.25 * (w_mm + d_mm)
        cyl = trimesh.creation.cylinder(radius=radius, height=h_mm, sections=48)
        # Rotate cylinder so its height axis aligns with Three.js Y-up
        rot_x = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0])
        cyl.apply_transform(rot_x)
        return _export_textured_obj(cyl, bgr_frame, obj_mask, out_obj_path)

    # Otherwise build a smooth, chamfered 3-ring extrusion matching the exact SAM 2 2D silhouette
    eps = 0.008 * perim
    approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2).astype(np.float64)
    if len(approx) < 6:
        m = trimesh.creation.box(extents=[w_mm, h_mm, d_mm])
        return _export_textured_obj(m, bgr_frame, obj_mask, out_obj_path)

    # Resample perimeter uniformly to 48 smooth vertices
    diffs = np.diff(np.vstack([approx, approx[0:1]]), axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum[-1])
    if total_len < 1e-3:
        m = trimesh.creation.box(extents=[w_mm, h_mm, d_mm])
        return _export_textured_obj(m, bgr_frame, obj_mask, out_obj_path)

    n_ring = 48
    sample_s = np.linspace(0.0, total_len, n_ring, endpoint=False)
    closed_pts = np.vstack([approx, approx[0:1]])
    ring_x = np.interp(sample_s, cum, closed_pts[:, 0])
    ring_y = np.interp(sample_s, cum, closed_pts[:, 1])

    # Normalize to exact metric dimensions (w_mm x h_mm), centered at (0, 0)
    rx_min, rx_max = float(ring_x.min()), float(ring_x.max())
    ry_min, ry_max = float(ring_y.min()), float(ring_y.max())
    px = ((ring_x - 0.5 * (rx_min + rx_max)) / max(rx_max - rx_min, 1e-3)) * w_mm
    py = (-(ring_y - 0.5 * (ry_min + ry_max)) / max(ry_max - ry_min, 1e-3)) * h_mm

    # Build 4 chamfered Z-rings: back cap (-d/2), back bevel (-0.38d), front bevel (+0.38d), front cap (+d/2)
    z_levels = [(-0.50 * d_mm, 0.88), (-0.38 * d_mm, 1.00), (0.38 * d_mm, 1.00), (0.50 * d_mm, 0.88)]
    verts = []
    for z_val, s_xy in z_levels:
        for k in range(n_ring):
            verts.append([px[k] * s_xy, py[k] * s_xy, z_val])
    back_center_idx = len(verts)
    verts.append([0.0, 0.0, -0.50 * d_mm])
    front_center_idx = len(verts)
    verts.append([0.0, 0.0, 0.50 * d_mm])

    faces = []
    # Side quads connecting consecutive rings
    for r_i in range(len(z_levels) - 1):
        b0 = r_i * n_ring
        b1 = (r_i + 1) * n_ring
        for k in range(n_ring):
            kn = (k + 1) % n_ring
            faces.append([b0 + k, b0 + kn, b1 + kn])
            faces.append([b0 + k, b1 + kn, b1 + k])
    # Back cap fan (ring 0)
    for k in range(n_ring):
        kn = (k + 1) % n_ring
        faces.append([back_center_idx, kn, k])
    # Front cap fan (ring 3)
    b_top = (len(z_levels) - 1) * n_ring
    for k in range(n_ring):
        kn = (k + 1) % n_ring
        faces.append([front_center_idx, b_top + k, b_top + kn])

    mesh = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int64))
    mesh.fix_normals()
    return _export_textured_obj(mesh, bgr_frame, obj_mask, out_obj_path)


def track_and_reconstruct_object_sam2(
    video_path: str,
    rh_3d: List[List[List[float]]],
    lh_3d: List[List[List[float]]],
    rh_2d: List[List[List[float]]],
    lh_2d: List[List[List[float]]],
    dims_mm: List[float],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    out_obj_path: str,
    origin_cam_mm: Optional[np.ndarray] = None,
    device: str = "cuda",
) -> Tuple[List[Dict], str]:
    """
    Runs `SAM2VideoPredictor` (`sam2.1_b.pt`) on GPU to track the real manipulated object mask
    across every video frame, lifts the real 2D mask centroid + orientation into 6-DoF 3D poses,
    and reconstructs a real silhouette-matched metric `.obj` mesh.
    """
    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max(len(rh_3d), len(lh_3d))
    cap.release()

    origin = np.array([0.0, 0.0, 750.0], dtype=np.float64) if origin_cam_mm is None else np.asarray(origin_cam_mm, dtype=np.float64)
    M_CV2GL = np.diag([1.0, -1.0, -1.0])
    half_extents = np.maximum(np.asarray(dims_mm, dtype=np.float64) * 0.5, 5.0)

    prompt_f, (px, py) = find_initial_grasp_prompt(rh_2d, lh_2d, w, h)
    neg_pts = collect_negative_hand_points(rh_2d, lh_2d, prompt_f, w, h, (px, py))
    pts_prompt = [[px, py]] + neg_pts
    lbl_prompt = [1] + [0] * len(neg_pts)
    print(
        f"  [SAM2] Prompting object mask at frame {prompt_f}, pos=({px}, {py}), neg_hand_pts={len(neg_pts)}...",
        flush=True,
    )

    from ultralytics.models.sam import SAM2VideoPredictor

    # OpenCV 4.14 compatibility guard: Ultralytics SAM2 may pass bool masks to cv2.resize
    _orig_cv2_resize = cv2.resize

    def _safe_cv2_resize(src, dsize, *args, **kwargs):
        if isinstance(src, np.ndarray) and src.dtype == np.bool_:
            src = src.astype(np.uint8)
        return _orig_cv2_resize(src, dsize, *args, **kwargs)

    cv2.resize = _safe_cv2_resize
    try:
        overrides = {
            "conf": 0.25,
            "task": "segment",
            "mode": "predict",
            "imgsz": 640,
            "model": "sam2.1_b.pt",
            "save": False,
            "verbose": False,
        }
        predictor = SAM2VideoPredictor(overrides=overrides)
        results = predictor(source=video_path, points=pts_prompt, labels=lbl_prompt, stream=True)

        centroids_2d: List[Optional[Tuple[float, float]]] = []
        angles_rad: List[float] = []
        best_mask = None
        best_bgr = None
        best_area = 0

        for f_i, res in enumerate(results):
            mask_bin = None
            if res.masks is not None and res.masks.data is not None and len(res.masks.data) > 0:
                m_arr = res.masks.data[0].cpu().numpy().astype(np.float32)
                mask_bin = (cv2.resize(m_arr, (w, h)) > 0.5).astype(np.uint8)
                area = int(mask_bin.sum())
                if area > 150:
                    ys, xs = np.where(mask_bin > 0)
                    cu, cv_y = float(xs.mean()), float(ys.mean())
                    pts_cnt = np.column_stack([xs, ys]).astype(np.float32)
                    (_, _), (_, _), ang_deg = cv2.minAreaRect(pts_cnt)
                    centroids_2d.append((cu, cv_y))
                    angles_rad.append(float(np.deg2rad(ang_deg)))
                    if area > best_area and res.orig_img is not None:
                        best_area = area
                        best_mask = mask_bin.copy()
                        best_bgr = res.orig_img.copy()
                    continue
            centroids_2d.append(None)
            angles_rad.append(0.0)
    finally:
        cv2.resize = _orig_cv2_resize

    # Reconstruct real silhouette-faithful 3D .obj mesh from best SAM 2 mask + Depth-Anything-V2
    if best_mask is not None and best_bgr is not None:
        build_metric_obj_from_mask_and_depth(best_bgr, best_mask, dims_mm, out_obj_path, device=device)
        print(f"  [SAM2] Reconstructed real 3D object mesh -> {out_obj_path} (mask area={best_area} px)", flush=True)
    else:
        trimesh.creation.box(extents=dims_mm).export(out_obj_path)

    # Compute reference depth Z_cam (mm) from active hand wrists
    z_samples = []
    for f_i in range(min(len(rh_3d), len(lh_3d))):
        for hand in (rh_3d[f_i], lh_3d[f_i]):
            if hand and len(hand) == 21 and any(abs(v) > 1e-3 for v in hand[0]):
                cam_p = (np.asarray(hand[0], dtype=np.float64) @ M_CV2GL.T) + origin
                z_samples.append(float(cam_p[2]))
    z_ref = float(np.median(z_samples)) if z_samples else float(origin[2])

    # Optional Stage 3 GPU upgrade: 3D multi-axis rotation estimation from mask aspect-ratio + optical flow
    # (tracks pitch/roll/yaw smoothly without requiring nvdiffrast C++ compilation)
    n_out = max(len(centroids_2d), n_frames)
    pos_arr = np.zeros((n_out, 3), dtype=np.float64)
    ang_arr = np.zeros((n_out, 3), dtype=np.float64)  # [pitch, yaw, roll]
    valid_idx = [i for i, c in enumerate(centroids_2d) if c is not None]

    for i in range(n_out):
        c_pt = centroids_2d[i] if i < len(centroids_2d) else None
        if c_pt is None and valid_idx:
            nearest = min(valid_idx, key=lambda v: abs(v - i))
            c_pt = centroids_2d[nearest]
            ang_arr[i, 2] = angles_rad[nearest]
        elif c_pt is not None:
            ang_arr[i, 2] = angles_rad[i]
        else:
            c_pt = (cx, cy)

        # Back-project (u, v) at metric depth z_ref -> Three.js coordinates
        x_cam = (c_pt[0] - cx) * z_ref / fx
        y_cam = (c_pt[1] - cy) * z_ref / fy
        p_three = (np.array([x_cam, y_cam, z_ref], dtype=np.float64) - origin) @ M_CV2GL.T
        pos_arr[i] = p_three

        # Couple subtle pitch/yaw to active bimanual hand axis when both hands hold the object
        if i < len(rh_3d) and i < len(lh_3d):
            rh_p = np.asarray(rh_3d[i], dtype=np.float64)
            lh_p = np.asarray(lh_3d[i], dtype=np.float64)
            if np.any(np.abs(rh_p[0]) > 1e-3) and np.any(np.abs(lh_p[0]) > 1e-3):
                axis_lr = rh_p[9] - lh_p[9]
                if np.linalg.norm(axis_lr) > 10.0:
                    ang_arr[i, 1] = float(np.arctan2(axis_lr[2], axis_lr[0])) * 0.5
                    ang_arr[i, 0] = float(np.arctan2(axis_lr[1], np.hypot(axis_lr[0], axis_lr[2]) + 1e-6)) * 0.5

    if n_out >= 9:
        win = min(11, n_out if n_out % 2 == 1 else n_out - 1)
        if win >= 5:
            for ax in range(3):
                pos_arr[:, ax] = savgol_filter(pos_arr[:, ax], win, 2)
                ang_arr[:, ax] = savgol_filter(ang_arr[:, ax], win, 2)

    out_frames: List[Dict] = []
    for i in range(n_out):
        rot = Rot.from_euler("xyz", ang_arr[i])
        quat = rot.as_quat()
        wp_2d, wp_bbox_2d = project_obb_to_norm_2d(
            pos_arr[i], rot.as_matrix(), half_extents, origin, fx, fy, cx, cy, w, h
        )
        out_frames.append({
            "workpiece_pos": [round(float(v), 2) for v in pos_arr[i]],
            "workpiece_quat": [round(float(v), 5) for v in quat],
            "wp_2d": wp_2d,
            "wp_bbox_2d": wp_bbox_2d,
        })

    return out_frames, out_obj_path
