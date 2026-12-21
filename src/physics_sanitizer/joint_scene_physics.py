"""
Joint Projective 2D->3D Scene Solver, Grasp Physics & Physical Sanity Warnings
(`src/physics_sanitizer/joint_scene_physics.py`).

Implements the clean Opsis <-> Praxis architectural boundary:
- Opsis provides canonical 3D object assets (`.obj`, CoACD hulls, metric dims, mass, role)
  and per-frame 2D video observations (`bbox_2d = [x1, y1, x2, y2]`).
- Praxis solves the joint 3D scene placement, support plane, hand-object contact, and
  per-frame physics states so 3D objects superpose cleanly with the 2D video:
  1. Projective 2D->3D Placement: computes secondary object `(X, Y, Z)` directly from
     observed `bbox_2d` + known metric dimensions + camera intrinsics `(fx, fy, cx, cy)`
     in Three.js Y-up right-handed space (`+X` right, `+Y` up, `+Z` toward camera).
  2. Consensus Support Plane + Ground Floor: fits a common support plane from immobile
     unheld objects (tabletop) and always guarantees a physical `ground_floor_y_mm` so
     physics/MuJoCo never falls into an infinite void.
  3. Hard Non-Penetration Barriers:
     - Solid Object <-> Solid Object (`SDF >= 2.0 mm`), while explicitly allowing smaller
       items inside hollow containers (`NESTED_IN_CONTAINER`).
     - Unconditional Rigid Hand <-> Object (`SDF >= 0.8 mm`, zero bone stretching).
  4. Grasp Physics & Open-Hand vs. Bimanual Rule:
     - A single open hand (thumb & index spread wide, fingers extended) or pointing finger
       cannot hold an object in mid-air (unimanual `HELD_RH`/`HELD_LH` forbidden).
     - Exception: bimanual flanking (`HELD_BIMANUAL`) IS valid even with open hands (e.g.
       holding a box between two palms).
     - Strict `<= 1` object held per hand per frame & zero-teleport continuity.
  5. Soft Physical Sanity Warnings exposed per-frame and clip-wide in Praxis Studio.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from src.physics_sanitizer.sdf import sdf_box

FINGERTIP_AND_PALM_IDX = (0, 4, 8, 12, 16, 20, 9)
FINGERTIP_IDX = (4, 8, 12, 16, 20)

CONTAINER_KEYWORDS = (
    "box", "packaging", "case", "tray", "mug", "bowl", "cup",
    "bag", "pouch", "jar", "basket", "crate", "drawer", "container",
)


def _is_valid_hand_list(joints) -> bool:
    if not isinstance(joints, list) or len(joints) != 21:
        return False
    arr = np.asarray(joints, dtype=np.float64)
    return bool(np.any(np.abs(arr) > 1e-3))


def _box_surface_distance_mm(pts: np.ndarray, center: np.ndarray, half_ext: np.ndarray) -> float:
    """Minimum signed Euclidean distance from 3D points to an axis-aligned box."""
    s = sdf_box(pts - center[None, :], half_ext)
    return float(np.min(s))


def _hand_palm_anchor(joints_arr: np.ndarray) -> np.ndarray:
    """Returns the palm-pinch grasp center (midpoint of thumb tip, index tip, and middle MCP)."""
    return (joints_arr[4] + joints_arr[8] + joints_arr[9]) / 3.0


def _parse_dims(dims_raw) -> np.ndarray:
    """
    Returns Three.js Y-up box extents `[X=width, Y=height, Z=depth]` in millimeters.
    Matches the exact vertex layout of Opsis/Praxis `.obj` meshes (`extents = [W, H, D]`).
    """
    if isinstance(dims_raw, dict):
        return np.array([
            max(8.0, float(dims_raw.get("width", 50.0))),
            max(8.0, float(dims_raw.get("height", 60.0))),
            max(8.0, float(dims_raw.get("depth", 40.0))),
        ], dtype=np.float64)
    if isinstance(dims_raw, (list, tuple)) and len(dims_raw) >= 3:
        # List convention in Opsis/Praxis specs is [width, depth, height] -> map to [X=W, Y=H, Z=D]
        return np.array([
            max(8.0, float(dims_raw[0])),
            max(8.0, float(dims_raw[2])),
            max(8.0, float(dims_raw[1])),
        ], dtype=np.float64)
    return np.array([50.0, 60.0, 40.0], dtype=np.float64)


def _is_hollow_container(obj_name: str, obj_role: str = "") -> bool:
    """Returns True if an object is a hollow container whose AABB may legitimately nest an inner item."""
    if str(obj_role or "").lower() == "container":
        return True
    low = str(obj_name or "").lower()
    return any(kw in low for kw in CONTAINER_KEYWORDS)


def _is_smaller_than(half_inner: np.ndarray, half_outer: np.ndarray) -> bool:
    """Returns True if `half_inner` has strictly smaller volume than `half_outer`."""
    vol_in = float(np.prod(np.maximum(half_inner, 1.0)))
    vol_out = float(np.prod(np.maximum(half_outer, 1.0)))
    return vol_in < vol_out * 0.85


def _is_pointing_gesture(h_arr: np.ndarray) -> bool:
    """Detects a pointing finger posture (index extended while middle/ring/pinky are curled)."""
    wrist = h_arr[0]
    d_index = float(np.linalg.norm(h_arr[8] - wrist))
    d_middle = float(np.linalg.norm(h_arr[12] - wrist))
    d_ring = float(np.linalg.norm(h_arr[16] - wrist))
    d_pinky = float(np.linalg.norm(h_arr[20] - wrist))
    if d_index < 30.0:
        return False
    return bool(d_ring < 0.72 * d_index and d_pinky < 0.70 * d_index and d_middle < 0.85 * d_index)


def _is_open_hand_unimanual(h_arr: np.ndarray) -> bool:
    """
    Detects a completely open hand (thumb tip 4 and index tip 8 spread wide apart with
    extended fingers). A single open hand cannot sustain a gravity-defying unimanual grasp,
    whereas TWO open hands CAN hold a box in `HELD_BIMANUAL` bilateral compression.
    """
    wrist = h_arr[0]
    d_index = float(np.linalg.norm(h_arr[8] - wrist))
    d_middle = float(np.linalg.norm(h_arr[12] - wrist))
    d_ring = float(np.linalg.norm(h_arr[16] - wrist))
    thumb_index_gap = float(np.linalg.norm(h_arr[4] - h_arr[8]))
    # Normalize against middle-finger reach so rule is scale-invariant (no artificial hand rescaling needed)
    if d_middle < 30.0:
        return False
    fingers_extended = (d_index > 0.82 * d_middle) and (d_ring > 0.78 * d_middle)
    wide_aperture = thumb_index_gap > 0.58 * d_middle
    return bool(fingers_extended and wide_aperture)


def _push_hand_rigidly_outside_box(
    h_arr: np.ndarray,
    box_center: np.ndarray,
    box_half: np.ndarray,
    min_clearance_mm: float = 0.8,
) -> np.ndarray:
    """
    Translates the entire 21-joint hand rigidly (0.00 mm bone stretching) outward
    whenever ANY joint penetrates the box (`sdf_box < min_clearance_mm`).
    Prefers lateral outward separation toward the wrist side rather than shoving hands under the box.
    """
    out = h_arr.copy()
    wrist_rel = out[0] - box_center
    for _ in range(8):
        local = out - box_center[None, :]
        s = sdf_box(local, box_half)
        min_idx = int(np.argmin(s))
        min_s = float(s[min_idx])
        if min_s >= min_clearance_mm:
            break
        pt = local[min_idx]
        pen_per_axis = (box_half + min_clearance_mm) - np.abs(pt)
        costs = pen_per_axis.copy()
        if pt[1] < 0.0 and abs(wrist_rel[0]) > box_half[0] * 0.5:
            costs[1] += 60.0
        axis = int(np.argmin(costs))
        if abs(wrist_rel[axis]) > box_half[axis] * 0.4:
            sign = 1.0 if wrist_rel[axis] >= 0.0 else -1.0
        else:
            sign = 1.0 if pt[axis] >= 0.0 else -1.0
        dist_to_face = (box_half[axis] + min_clearance_mm) - sign * pt[axis]
        shift = np.zeros(3, dtype=np.float64)
        shift[axis] = sign * (max(0.0, float(dist_to_face)) + 0.5)
        out = out + shift[None, :]
    return out


def _separate_box_outside_box(
    pos_movable: np.ndarray,
    half_movable: np.ndarray,
    pos_anchor: np.ndarray,
    half_anchor: np.ndarray,
    clearance_mm: float = 2.0,
) -> Tuple[np.ndarray, bool]:
    """Enforces hard solid Object <-> Object non-penetration along minimum separating axis."""
    delta = pos_movable - pos_anchor
    min_sep = half_movable + half_anchor + clearance_mm
    overlap = min_sep - np.abs(delta)
    if np.all(overlap > 0.0):
        costs = overlap.copy()
        if delta[1] < 0.0:
            costs[1] += 80.0
        axis = int(np.argmin(costs))
        sign = 1.0 if delta[axis] >= 0.0 else -1.0
        if axis == 1 and delta[1] < 0.0:
            sign = 1.0
        out = pos_movable.copy()
        out[axis] = pos_anchor[axis] + sign * min_sep[axis]
        return out, True
    return pos_movable, False


def _project_box_3d_to_2d_corners(
    center_mm: np.ndarray,
    half_ext_mm: np.ndarray,
    wp_pos_mm: np.ndarray,
    u0_px: float,
    v0_px: float,
    d_cam_ref: float,
    fx: float,
    fy: float,
    img_w: float,
    img_h: float,
    rot_mat: Optional[np.ndarray] = None,
    cam_pitch_deg: float = 35.0,
) -> List[List[float]]:
    """
    Projects the 8 corners of a 3D oriented parallelepiped (Three.js Y-up:
    `+X` right, `+Y` up, `+Z` toward camera, rotated by `rot_mat` and viewed from
    an elevated tabletop camera tilted downward by `cam_pitch_deg`) into normalized
    2D image coords `[u, v]` — producing true 3D perspective trapezoids rather than
    flat top-down rectangles.
    """
    dx_h, dy_h, dz_h = float(half_ext_mm[0]), float(half_ext_mm[1]), float(half_ext_mm[2])
    offsets = np.array([
        (-dx_h, -dy_h, +dz_h), (+dx_h, -dy_h, +dz_h), (+dx_h, +dy_h, +dz_h), (-dx_h, +dy_h, +dz_h),
        (-dx_h, -dy_h, -dz_h), (+dx_h, -dy_h, -dz_h), (+dx_h, +dy_h, -dz_h), (-dx_h, +dy_h, -dz_h),
    ], dtype=np.float64)
    if rot_mat is not None:
        offsets = offsets @ rot_mat.T
    r_cam = Rot.from_euler("x", float(cam_pitch_deg), degrees=True).as_matrix()
    offsets = offsets @ r_cam.T
    corners_2d: List[List[float]] = []
    for ox, oy, oz in offsets:
        px = float(center_mm[0]) + float(ox)
        py = float(center_mm[1]) + float(oy)
        pz = float(center_mm[2]) + float(oz)
        z_cam = max(80.0, d_cam_ref - (pz - float(wp_pos_mm[2])))
        u = (u0_px + fx * (px - float(wp_pos_mm[0])) / z_cam) / img_w
        v = (v0_px - fy * (py - float(wp_pos_mm[1])) / z_cam) / img_h
        corners_2d.append([round(u, 5), round(v, 5)])
    return corners_2d


def _palm_rotation_matrix(h_arr: np.ndarray) -> Optional[np.ndarray]:
    """Computes an orthonormal 3x3 palm frame rotation matrix from Wrist(0), IndexMCP(5), MidMCP(9), PinkyMCP(17)."""
    y_ax = h_arr[9] - h_arr[0]
    x_ax = h_arr[5] - h_arr[17]
    ny, nx = float(np.linalg.norm(y_ax)), float(np.linalg.norm(x_ax))
    if ny < 5.0 or nx < 5.0:
        return None
    y_ax = y_ax / ny
    x_ax = x_ax / nx
    z_ax = np.cross(x_ax, y_ax)
    nz = float(np.linalg.norm(z_ax))
    if nz < 1e-4:
        return None
    z_ax = z_ax / nz
    x_ax = np.cross(y_ax, z_ax)
    return np.column_stack([x_ax, y_ax, z_ax])


def _solve_projective_2d_to_3d(
    traj: Dict,
    wp_pos: np.ndarray,
    wp_dims: np.ndarray,
    scene_objs: List[Dict],
) -> Tuple[np.ndarray, int, float]:
    """
    Homogeneous Projective 2D->3D Object Placement Solver:
    Treats ALL objects in `scene_objects[0..N]` uniformly as an unordered bag of 3D
    assets from Opsis. Computes the scene camera depth reference `d_cam_ref` from the
    median across ALL objects with valid `bbox_2d` (not just `obj[0]`), and solves
    every visible object's 3D position `(X, Y, Z)` in Three.js Y-up right-handed space
    (`+X` right, `+Y` up, `+Z` toward camera) so every 3D object superposes on the video.
    """
    frames = traj.get("frames") or []
    n_frames = len(frames)
    intr = traj.get("camera_intrinsics") or {}
    fx = max(200.0, float(intr.get("fx") or 1108.51))
    fy = max(200.0, float(intr.get("fy") or fx))
    cx = float(intr.get("cx") or 640.0)
    cy = float(intr.get("cy") or 360.0)
    img_w = max(160.0, cx * 2.0)
    img_h = max(120.0, cy * 2.0)

    # Fallback median shift between Praxis reference frame and Opsis frame across all objects
    frame_shift_mm = np.zeros(3, dtype=np.float64)
    if scene_objs:
        obj0_tr = scene_objs[0].get("trajectory_6dof") or []
        valid_deltas = []
        for i in range(min(n_frames, len(obj0_tr))):
            st = obj0_tr[i]
            if isinstance(st, dict) and st.get("visible") and isinstance(st.get("pos"), list) and len(st["pos"]) == 3:
                valid_deltas.append(wp_pos[i] - np.asarray(st["pos"], dtype=np.float64))
        if valid_deltas:
            frame_shift_mm = np.median(np.asarray(valid_deltas, dtype=np.float64), axis=0)

    # Homogeneous scene camera depth `d_cam_ref` estimated across ALL objects in the bag
    d_cam_samples: List[float] = []
    for k_obj, obj in enumerate(scene_objs):
        odims = _parse_dims(obj.get("dims_mm"))
        tr = obj.get("trajectory_6dof") or []
        for st in tr[::max(1, len(tr) // 30)]:
            if isinstance(st, dict) and st.get("visible"):
                bk = st.get("bbox_2d")
                if isinstance(bk, list) and len(bk) == 4:
                    bw_px = max(12.0, (float(bk[2]) - float(bk[0])) * img_w)
                    bh_px = max(12.0, (float(bk[3]) - float(bk[1])) * img_h)
                    d_cam_samples.append(0.5 * (fx * float(odims[0]) / bw_px + fy * float(odims[1]) / bh_px))
    d_cam_ref = float(np.clip(np.median(d_cam_samples), 240.0, 1200.0)) if d_cam_samples else 520.0

    obj0_tr = (scene_objs[0].get("trajectory_6dof") or []) if scene_objs else []
    proj_solved = 0
    for k_obj, obj in enumerate(scene_objs):
        tr = obj.get("trajectory_6dof")
        if not isinstance(tr, list) or len(tr) == 0:
            continue
        sec_dims = _parse_dims(obj.get("dims_mm"))
        for i in range(min(n_frames, len(tr))):
            st = tr[i]
            if not isinstance(st, dict) or not st.get("visible"):
                continue
            if k_obj == 0:
                st["pos"] = [round(float(v), 2) for v in wp_pos[i]]
                continue

            bk = st.get("bbox_2d")
            b0 = obj0_tr[i].get("bbox_2d") if (i < len(obj0_tr) and isinstance(obj0_tr[i], dict)) else None
            wp2d = frames[i].get("wp_2d")
            if isinstance(b0, list) and len(b0) == 4:
                u0_px = 0.5 * (float(b0[0]) + float(b0[2])) * img_w
                v0_px = 0.5 * (float(b0[1]) + float(b0[3])) * img_h
                b0_bot_v = float(b0[3])
            elif isinstance(wp2d, list) and len(wp2d) == 2:
                u0_px = float(wp2d[0]) * img_w
                v0_px = float(wp2d[1]) * img_h
                b0_bot_v = float(wp2d[1])
            else:
                u0_px, v0_px, b0_bot_v = cx, cy, None

            if isinstance(bk, list) and len(bk) == 4:
                uk_px = 0.5 * (float(bk[0]) + float(bk[2])) * img_w
                vk_px = 0.5 * (float(bk[1]) + float(bk[3])) * img_h
                bw_k = max(10.0, (float(bk[2]) - float(bk[0])) * img_w)
                bh_k = max(10.0, (float(bk[3]) - float(bk[1])) * img_h)

                d_est_k = 0.5 * (fx * float(sec_dims[0]) / bw_k + fy * float(sec_dims[1]) / bh_k)
                d_k = float(np.clip(0.35 * d_est_k + 0.65 * d_cam_ref, d_cam_ref - 90.0, d_cam_ref + 90.0))

                x_k = float(wp_pos[i, 0]) + (uk_px - u0_px) * d_k / fx
                y_k = float(wp_pos[i, 1]) - (vk_px - v0_px) * d_k / fy
                dz_k = float(np.clip(d_cam_ref - d_k, -60.0, 60.0))
                if b0_bot_v is not None and abs(float(bk[3]) - b0_bot_v) < 0.04:
                    dz_k *= 0.25

                z_k = float(wp_pos[i, 2]) + dz_k
                st["pos"] = [round(x_k, 2), round(y_k, 2), round(z_k, 2)]
                proj_solved += 1
            elif isinstance(st.get("pos"), list) and len(st["pos"]) == 3:
                aligned = np.asarray(st["pos"], dtype=np.float64) + frame_shift_mm
                dz = aligned[2] - wp_pos[i, 2]
                if abs(dz) > 45.0:
                    aligned[2] = wp_pos[i, 2] + float(np.clip(dz, -45.0, 45.0))
                st["pos"] = [round(float(v), 2) for v in aligned]

    return frame_shift_mm, proj_solved, d_cam_ref


def _reconcile_hands_to_2d_video_and_limit_kinematics(
    traj: Dict,
    wp_pos: np.ndarray,
    d_cam_ref: float,
    y_floor_mm: float,
    max_step_mm: float = 35.0,
    max_accel_mm: float = 18.0,
    apply_2d_pull: bool = True,
) -> int:
    """
    1. 2D-Anchored Hand Alignment: reconciles each hand's 3D wrist `(X, Y)` smoothly toward
       the exact pinhole projection of its 2D video wrist (`rh_2d[0]`, `lh_2d[0]`) relative
       to the scene plane so two hands at the same height in the video are ALWAYS at the same
       height in 3D (fixes the 8cm vertical offset on Victorinox frame 540!).
    2. Tabletop Floor Constraint: prevents any hand joint from sinking below `y_floor_mm`.
    3. Hard Kinematic Velocity & Acceleration Limiter (`<= 35 mm/frame` ~= 1.05 m/s,
       `<= 18 mm/frame^2` ~= 1.6 G): eliminates violent multi-G teleport kicks when a new
       secondary object suddenly appears inside an existing hand (e.g. cylinder at frame 563).
    """
    frames = traj.get("frames") or []
    n_frames = len(frames)
    if n_frames == 0:
        return 0

    intr = traj.get("camera_intrinsics") or {}
    fx = max(200.0, float(intr.get("fx") or 1108.51))
    fy = max(200.0, float(intr.get("fy") or fx))
    cx = float(intr.get("cx") or 640.0)
    cy = float(intr.get("cy") or 360.0)
    img_w = max(160.0, cx * 2.0)
    img_h = max(120.0, cy * 2.0)

    scene_objs = traj.get("scene_objects") or []
    obj0_tr = (scene_objs[0].get("trajectory_6dof") or []) if scene_objs else []

    clamped_count = 0
    for h_key, h2_key in (("rh_joints", "rh_2d"), ("lh_joints", "lh_2d")):
        prev_wrist: Optional[np.ndarray] = None
        prev_vel = np.zeros(3, dtype=np.float64)

        for i, fr in enumerate(frames):
            if not _is_valid_hand_list(fr.get(h_key)):
                prev_wrist = None
                prev_vel = np.zeros(3, dtype=np.float64)
                continue

            h_arr = np.asarray(fr[h_key], dtype=np.float64)
            h2 = fr.get(h2_key)
            if apply_2d_pull and isinstance(h2, list) and len(h2) == 21 and isinstance(h2[0], list) and h2[0][0] > -0.5:
                u_h = float(h2[0][0]) * img_w
                v_h = float(h2[0][1]) * img_h
                b0 = obj0_tr[i].get("bbox_2d") if (i < len(obj0_tr) and isinstance(obj0_tr[i], dict)) else None
                wp2d = fr.get("wp_2d")
                if isinstance(b0, list) and len(b0) == 4:
                    u0_px = 0.5 * (float(b0[0]) + float(b0[2])) * img_w
                    v0_px = 0.5 * (float(b0[1]) + float(b0[3])) * img_h
                elif isinstance(wp2d, list) and len(wp2d) == 2:
                    u0_px = float(wp2d[0]) * img_w
                    v0_px = float(wp2d[1]) * img_h
                else:
                    u0_px, v0_px = cx, cy

                target_x = float(wp_pos[i, 0]) + (u_h - u0_px) * d_cam_ref / fx
                target_y = float(wp_pos[i, 1]) - (v_h - v0_px) * d_cam_ref / fy
                dx = (target_x - h_arr[0, 0]) * 0.50
                dy = (target_y - h_arr[0, 1]) * 0.75
                if abs(dx) < 180.0 and abs(dy) < 180.0:
                    h_arr[:, 0] += dx
                    h_arr[:, 1] += dy

            min_hand_y = float(np.min(h_arr[:, 1]))
            if min_hand_y < y_floor_mm - 5.0:
                h_arr[:, 1] += (y_floor_mm - 5.0 - min_hand_y)

            cur_wrist = h_arr[0].copy()
            if prev_wrist is not None:
                step = cur_wrist - prev_wrist
                accel = step - prev_vel
                a_norm = float(np.linalg.norm(accel))
                if a_norm > max_accel_mm:
                    step = prev_vel + (accel / a_norm) * max_accel_mm
                    clamped_count += 1
                s_norm = float(np.linalg.norm(step))
                if s_norm > max_step_mm:
                    step = (step / s_norm) * max_step_mm
                    clamped_count += 1
                target_wrist = prev_wrist + step
                shift = target_wrist - cur_wrist
                if float(np.linalg.norm(shift)) > 1e-3:
                    h_arr = h_arr + shift[None, :]
                prev_vel = step
                prev_wrist = h_arr[0].copy()
            else:
                prev_wrist = cur_wrist
                prev_vel = np.zeros(3, dtype=np.float64)

            fr[h_key] = [[round(float(c), 2) for c in pt] for pt in h_arr]
    return clamped_count


def _reproject_all_object_boxes_2d(
    traj: Dict,
    wp_pos: np.ndarray,
    wp_half: np.ndarray,
    scene_objs: List[Dict],
    d_cam_ref: float,
    cam_pitch_deg: float = 35.0,
) -> None:
    """
    Computes the exact 8-corner 2D projected parallelepiped (`bbox_3d_2d`) for EVERY
    visible object (`obj[0..N]`) from its final 3D position + metric dims so Praxis
    Studio superposes every 3D object's wireframe box live over the 2D video.
    """
    frames = traj.get("frames") or []
    n_frames = len(frames)
    intr = traj.get("camera_intrinsics") or {}
    fx = max(200.0, float(intr.get("fx") or 1108.51))
    fy = max(200.0, float(intr.get("fy") or fx))
    cx = float(intr.get("cx") or 640.0)
    cy = float(intr.get("cy") or 360.0)
    img_w = max(160.0, cx * 2.0)
    img_h = max(120.0, cy * 2.0)

    obj0_tr = (scene_objs[0].get("trajectory_6dof") or []) if scene_objs else []

    for i in range(n_frames):
        b0 = obj0_tr[i].get("bbox_2d") if (i < len(obj0_tr) and isinstance(obj0_tr[i], dict)) else None
        wp2d = frames[i].get("wp_2d")
        if isinstance(b0, list) and len(b0) == 4:
            u0_px = 0.5 * (float(b0[0]) + float(b0[2])) * img_w
            v0_px = 0.5 * (float(b0[1]) + float(b0[3])) * img_h
        elif isinstance(wp2d, list) and len(wp2d) == 2:
            u0_px = float(wp2d[0]) * img_w
            v0_px = float(wp2d[1]) * img_h
        else:
            u0_px, v0_px = cx, cy

        # Update primary workpiece 8-corner rotated 3D glass-cage box
        wp_q = frames[i].get("workpiece_quat")
        wp_rmat = Rot.from_quat(wp_q).as_matrix() if (isinstance(wp_q, list) and len(wp_q) == 4) else None
        wp_corners = _project_box_3d_to_2d_corners(
            wp_pos[i], wp_half, wp_pos[i], u0_px, v0_px, d_cam_ref, fx, fy, img_w, img_h,
            rot_mat=wp_rmat, cam_pitch_deg=cam_pitch_deg,
        )
        frames[i]["wp_bbox_2d"] = wp_corners
        if i < len(obj0_tr) and isinstance(obj0_tr[i], dict):
            obj0_tr[i]["bbox_3d_2d"] = wp_corners

        # Compute 8-corner rotated 3D glass-cage box for every visible secondary object
        for k_obj in range(1, len(scene_objs)):
            tr = scene_objs[k_obj].get("trajectory_6dof") or []
            if i < len(tr) and isinstance(tr[i], dict):
                st = tr[i]
                if st.get("visible") and isinstance(st.get("pos"), list) and len(st["pos"]) == 3:
                    o_half = _parse_dims(scene_objs[k_obj].get("dims_mm")) * 0.5
                    oq = st.get("quat")
                    o_rmat = Rot.from_quat(oq).as_matrix() if (isinstance(oq, list) and len(oq) == 4) else None
                    st["bbox_3d_2d"] = _project_box_3d_to_2d_corners(
                        np.asarray(st["pos"], dtype=np.float64),
                        o_half,
                        wp_pos[i],
                        u0_px,
                        v0_px,
                        d_cam_ref,
                        fx,
                        fy,
                        img_w,
                        img_h,
                        rot_mat=o_rmat,
                        cam_pitch_deg=cam_pitch_deg,
                    )
                else:
                    st["bbox_3d_2d"] = []


def _fit_tilted_support_plane(
    pts_xyz: List[Tuple[float, float, float]],
    fallback_y_mm: float,
) -> Tuple[float, float, float, float]:
    """
    Fits a 3D tilted support plane `y = a*x + b*z + c` across stationary unheld object
    base points `(x, y_bot, z)` using least squares with a safe physical tilt clamp (<= 20 deg).
    Falls back cleanly to horizontal `y = fallback_y_mm` when points lack spatial spread.
    Returns `(a, b, c, tilt_deg)`.
    """
    if len(pts_xyz) < 6:
        return 0.0, 0.0, fallback_y_mm, 0.0
    arr = np.asarray(pts_xyz, dtype=np.float64)
    # Require genuine spatial spread in X or Z (>= 40 mm) to avoid fitting noise
    span_x = float(np.ptp(arr[:, 0]))
    span_z = float(np.ptp(arr[:, 2]))
    if max(span_x, span_z) < 40.0:
        return 0.0, 0.0, float(np.percentile(arr[:, 1], 15)), 0.0

    A = np.column_stack([arr[:, 0], arr[:, 2], np.ones(len(arr), dtype=np.float64)])
    y = arr[:, 1]
    try:
        # 2-pass robust IRLS (downweight vertical outliers)
        coeffs, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        resid = np.abs(y - A @ coeffs)
        w = 1.0 / np.maximum(resid, 5.0)
        Aw = A * w[:, None]
        yw = y * w
        coeffs, _, _, _ = np.linalg.lstsq(Aw, yw, rcond=None)
        a, b, c = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
        # Clamp slope to <= tan(20 deg) ~= 0.364 so noisy estimates never produce wild planes
        slope_norm = float(np.hypot(a, b))
        if slope_norm > 0.364:
            scale = 0.364 / slope_norm
            a *= scale
            b *= scale
            c = float(np.median(y - a * arr[:, 0] - b * arr[:, 2]))
            slope_norm = 0.364
        tilt_deg = float(np.degrees(np.arctan(slope_norm)))
        return a, b, c, round(tilt_deg, 2)
    except Exception:
        return 0.0, 0.0, fallback_y_mm, 0.0


def align_and_couple_scene_trajectory(
    traj: Dict,
    video_path: str = "",
    models_dir: str = "",
) -> Dict:
    """
    Runs the holistic 5-stage physical coherence pass in-place on a Praxis trajectory dict:
    0. Optional Dense 30 FPS 2D Optical-Flow Tracking + Visual Render-and-Compare Initial
       3D Orientation across ALL objects (when `video_path` & `models_dir` are provided).
    1. Homogeneous Projective 2D->3D placement of all objects from `bbox_2d` + metric dims.
    2. Hard Solid Object <-> Object Non-Penetration (`SDF >= 2.0 mm`, allowing hollow containers)
       + zero-teleport continuity (`<= 30 mm/frame`).
    3. Unconditional Rigid Hand <-> Object Non-Penetration (`SDF >= 0.8 mm`).
    4. Tilted 3D Support Plane + Ground Floor + Open-Hand vs. Bimanual Grasp State Machine
       + Uniform Rotation Coupling (initial + grasp + free-rolling) + Rest-State Inertia Lock
       + Soft Physical Sanity Warnings.
    """
    frames = traj.get("frames") or []
    n_frames = len(frames)
    if n_frames == 0:
        traj["physics_warnings"] = []
        return {"frames": 0, "warnings": 0}

    fps = float(traj.get("fps") or 30.0)
    dt = 1.0 / max(fps, 1.0)
    wp_dims = _parse_dims(traj.get("workpiece_dims_mm"))
    wp_half = wp_dims * 0.5
    max_wp_dim = float(np.max(wp_dims))

    wp_pos = np.array([fr.get("workpiece_pos", [0.0, 0.0, 0.0]) for fr in frames], dtype=np.float64)
    scene_objs: List[Dict] = list(traj.get("scene_objects") or [])

    # ------------------------------------------------------------------
    # STAGE 0: Dense 30 FPS 2D Optical-Flow Tracking + Visual 3D Initial Orientation
    # ------------------------------------------------------------------
    dense_flow_audit = {"tracked_objects": 0, "refined_frames": 0}
    orientation_audit: Dict[str, Dict] = {}
    if video_path and scene_objs:
        try:
            from src.pose_extraction.dense_object_tracker_2d import track_dense_bboxes_optical_flow
            dense_flow_audit = track_dense_bboxes_optical_flow(video_path, scene_objs)
        except Exception:
            pass
        if models_dir:
            try:
                from src.pose_extraction.visual_6dof_orienter import orient_all_scene_objects_from_video
                orientation_audit = orient_all_scene_objects_from_video(video_path, scene_objs, models_dir)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # STAGE 1: Projective 2D->3D Object Placement (Video-Superposed!)
    # ------------------------------------------------------------------
    frame_shift_mm, projective_solved, d_cam_ref = _solve_projective_2d_to_3d(traj, wp_pos, wp_dims, scene_objs)

    # ------------------------------------------------------------------
    # STAGE 2: Object <-> Object Non-Penetration (Hollow-Container Aware) + Continuity
    # ------------------------------------------------------------------
    obj_obj_resolved = 0
    wp_is_container = _is_hollow_container(
        str(traj.get("workpiece_name") or ""),
        str(scene_objs[0].get("role") or "") if scene_objs else "",
    )
    for k_obj in range(1, len(scene_objs)):
        obj = scene_objs[k_obj]
        tr = obj.get("trajectory_6dof")
        if not isinstance(tr, list) or len(tr) == 0:
            continue
        sec_half = _parse_dims(obj.get("dims_mm")) * 0.5
        sec_is_container = _is_hollow_container(str(obj.get("name") or ""), str(obj.get("role") or ""))

        claimed_hand = str(obj.get("held_by") or "TABLETOP").upper()
        earlier_holders = {
            str(scene_objs[j].get("held_by") or "").upper()
            for j in range(1, k_obj)
            if str(scene_objs[j].get("held_by") or "").upper() in ("RH", "LH")
        }
        if claimed_hand in earlier_holders:
            obj["held_by"] = "TABLETOP"
            claimed_hand = "TABLETOP"

        prev_pos: Optional[np.ndarray] = None
        for i in range(min(n_frames, len(tr))):
            st = tr[i]
            if not isinstance(st, dict) or not st.get("visible") or not isinstance(st.get("pos"), list) or len(st["pos"]) != 3:
                prev_pos = None
                continue
            pos_i = np.asarray(st["pos"], dtype=np.float64)

            # Local grasp coupling ONLY if hand is already in contact (<= 45mm) and NOT pointing/open
            if claimed_hand in ("RH", "LH"):
                h_key = "rh_joints" if claimed_hand == "RH" else "lh_joints"
                fr = frames[i]
                if _is_valid_hand_list(fr.get(h_key)):
                    h_arr = np.asarray(fr[h_key], dtype=np.float64)
                    if not _is_pointing_gesture(h_arr) and not _is_open_hand_unimanual(h_arr):
                        d_hand = _box_surface_distance_mm(h_arr[list(FINGERTIP_AND_PALM_IDX)], pos_i, sec_half)
                        if d_hand <= 45.0:
                            palm = _hand_palm_anchor(h_arr)
                            pos_i = 0.70 * pos_i + 0.30 * palm

            # Zero-teleport continuity bound (<= 30 mm/frame)
            if prev_pos is not None:
                step_vec = pos_i - prev_pos
                step_len = float(np.linalg.norm(step_vec))
                if step_len > 30.0:
                    pos_i = prev_pos + (step_vec / step_len) * 30.0

            # Object <-> Primary Workpiece Non-Penetration (allow nesting inside hollow containers)
            allow_nesting_with_wp = (
                (wp_is_container and _is_smaller_than(sec_half, wp_half))
                or (sec_is_container and _is_smaller_than(wp_half, sec_half))
            )
            if allow_nesting_with_wp:
                st["_nested_in_container"] = bool(np.all((sec_half + wp_half) - np.abs(pos_i - wp_pos[i]) > 0.0))
            else:
                pos_i, did_sep = _separate_box_outside_box(pos_i, sec_half, wp_pos[i], wp_half, clearance_mm=2.0)
                if did_sep:
                    obj_obj_resolved += 1

            # Secondary <-> Earlier Secondary Non-Penetration
            for j_prev in range(1, k_obj):
                tr_prev = scene_objs[j_prev].get("trajectory_6dof")
                if isinstance(tr_prev, list) and i < len(tr_prev):
                    st_p = tr_prev[i]
                    if isinstance(st_p, dict) and st_p.get("visible") and isinstance(st_p.get("pos"), list) and len(st_p["pos"]) == 3:
                        p_half = _parse_dims(scene_objs[j_prev].get("dims_mm")) * 0.5
                        prev_is_container = _is_hollow_container(
                            str(scene_objs[j_prev].get("name") or ""),
                            str(scene_objs[j_prev].get("role") or ""),
                        )
                        allow_nest_pair = (
                            (prev_is_container and _is_smaller_than(sec_half, p_half))
                            or (sec_is_container and _is_smaller_than(p_half, sec_half))
                        )
                        if not allow_nest_pair:
                            pos_i, did_sep2 = _separate_box_outside_box(
                                pos_i, sec_half, np.asarray(st_p["pos"], dtype=np.float64), p_half, clearance_mm=2.0
                            )
                            if did_sep2:
                                obj_obj_resolved += 1

            st["pos"] = [round(float(v), 2) for v in pos_i]
            prev_pos = pos_i

    # ------------------------------------------------------------------
    # STAGE 3: 2D-Anchored Hand Alignment + Rigid SDF + 1.6G Kinematic Limiter
    # ------------------------------------------------------------------
    bottom_y_est = float(np.percentile(wp_pos[:, 1] - wp_half[1], 10))
    kinematic_clamps = _reconcile_hands_to_2d_video_and_limit_kinematics(
        traj, wp_pos, d_cam_ref, y_floor_mm=bottom_y_est
    )
    coupled_frames = 0
    hand_pen_fixed = 0
    obj_last_rot: Dict[int, Rot] = {}
    for k_obj, obj in enumerate(scene_objs):
        iq = obj.get("initial_quat_xyzw")
        if isinstance(iq, list) and len(iq) == 4:
            try:
                obj_last_rot[k_obj] = Rot.from_quat(iq)
            except Exception:
                obj_last_rot[k_obj] = Rot.identity()
    obj_grasp_rot_offset: Dict[int, Optional[Rot]] = {}
    obj_grasp_holder: Dict[int, Optional[str]] = {}
    obj_rest_lock_pos: Dict[int, Optional[np.ndarray]] = {}
    obj_rest_lock_bbox: Dict[int, Optional[np.ndarray]] = {}

    for i, fr in enumerate(frames):
        wp_c = wp_pos[i]
        for h_key in ("rh_joints", "lh_joints"):
            if not _is_valid_hand_list(fr.get(h_key)):
                continue
            h_arr = np.asarray(fr[h_key], dtype=np.float64)
            tips = h_arr[list(FINGERTIP_IDX)]
            surf_d = _box_surface_distance_mm(tips, wp_c, wp_half)

            if 18.0 < surf_d < max(160.0, max_wp_dim * 2.2) and not _is_pointing_gesture(h_arr):
                anchor = _hand_palm_anchor(h_arr)
                vec = wp_c - anchor
                v_norm = float(np.linalg.norm(vec))
                if v_norm > 1e-3:
                    pull_mag = max(0.0, surf_d - 4.0) * 0.55
                    h_arr = h_arr + ((vec / v_norm) * pull_mag)[None, :]
                    coupled_frames += 1

            if _box_surface_distance_mm(h_arr, wp_c, wp_half) < 0.8:
                h_arr = _push_hand_rigidly_outside_box(h_arr, wp_c, wp_half, min_clearance_mm=0.8)
                hand_pen_fixed += 1

            for k_obj in range(1, len(scene_objs)):
                tr = scene_objs[k_obj].get("trajectory_6dof")
                if isinstance(tr, list) and i < len(tr):
                    st = tr[i]
                    if isinstance(st, dict) and st.get("visible") and isinstance(st.get("pos"), list) and len(st["pos"]) == 3:
                        o_c = np.asarray(st["pos"], dtype=np.float64)
                        o_h = _parse_dims(scene_objs[k_obj].get("dims_mm")) * 0.5
                        if _box_surface_distance_mm(h_arr, o_c, o_h) < 0.8:
                            # Seat small newly-appeared objects cleanly at the grasp pocket instead of kicking the hand!
                            if float(np.max(o_h)) < 35.0:
                                palm = _hand_palm_anchor(h_arr)
                                d_vec = o_c - palm
                                dn = float(np.linalg.norm(d_vec))
                                if dn > 1e-3:
                                    st["pos"] = [round(float(v), 2) for v in (palm + (d_vec / dn) * (float(np.max(o_h)) + 6.0))]
                            else:
                                h_arr = _push_hand_rigidly_outside_box(h_arr, o_c, o_h, min_clearance_mm=0.8)
                                if _box_surface_distance_mm(h_arr, wp_c, wp_half) < 0.5:
                                    h_arr = _push_hand_rigidly_outside_box(h_arr, wp_c, wp_half, min_clearance_mm=0.5)

            fr[h_key] = [[round(float(c), 2) for c in pt] for pt in h_arr]

    kinematic_clamps += _reconcile_hands_to_2d_video_and_limit_kinematics(
        traj, wp_pos, d_cam_ref, y_floor_mm=bottom_y_est, apply_2d_pull=False
    )

    # Final hard SDF guarantee: zero joints ever penetrate the workpiece after kinematic smoothing
    for i, fr in enumerate(frames):
        wp_c = wp_pos[i]
        for h_key in ("rh_joints", "lh_joints"):
            if not _is_valid_hand_list(fr.get(h_key)):
                continue
            h_arr = np.asarray(fr[h_key], dtype=np.float64)
            if _box_surface_distance_mm(h_arr, wp_c, wp_half) < 0.5:
                h_arr = _push_hand_rigidly_outside_box(h_arr, wp_c, wp_half, min_clearance_mm=0.5)
                fr[h_key] = [[round(float(c), 2) for c in pt] for pt in h_arr]

    # ------------------------------------------------------------------
    # STAGE 4: Consensus Support Plane + Open-Hand/Bimanual State Machine + Warnings
    # ------------------------------------------------------------------
    wp_vel = np.zeros(n_frames, dtype=np.float64)
    if n_frames > 1:
        wp_vel[1:] = np.linalg.norm(np.diff(wp_pos, axis=0), axis=1) / dt

    # Pre-compute secondary object velocities
    sec_vels: Dict[int, np.ndarray] = {}
    for k_obj in range(1, len(scene_objs)):
        tr = scene_objs[k_obj].get("trajectory_6dof") or []
        v_arr = np.zeros(n_frames, dtype=np.float64)
        prev_p = None
        for i in range(min(n_frames, len(tr))):
            st = tr[i]
            if isinstance(st, dict) and st.get("visible") and isinstance(st.get("pos"), list) and len(st["pos"]) == 3:
                cur_p = np.asarray(st["pos"], dtype=np.float64)
                if prev_p is not None:
                    v_arr[i] = float(np.linalg.norm(cur_p - prev_p)) / dt
                prev_p = cur_p
            else:
                prev_p = None
        sec_vels[k_obj] = v_arr

    # Consensus 3D Tilted Support Plane `y = a*x + b*z + c` from ALL stationary object bases
    bottom_y_all = wp_pos[:, 1] - wp_half[1]
    min_y_floor = float(np.percentile(bottom_y_all, 5))
    stationary_pts_xyz: List[Tuple[float, float, float]] = [
        (float(wp_pos[i, 0]), float(bottom_y_all[i]), float(wp_pos[i, 2]))
        for i in range(n_frames)
        if wp_vel[i] < 20.0
    ]
    for k_obj in range(1, len(scene_objs)):
        tr = scene_objs[k_obj].get("trajectory_6dof") or []
        oh = _parse_dims(scene_objs[k_obj].get("dims_mm")) * 0.5
        for i in range(min(n_frames, len(tr))):
            st = tr[i]
            if isinstance(st, dict) and st.get("visible") and isinstance(st.get("pos"), list) and len(st["pos"]) == 3:
                if sec_vels[k_obj][i] < 20.0:
                    stationary_pts_xyz.append((float(st["pos"][0]), float(st["pos"][1]) - float(oh[1]), float(st["pos"][2])))

    has_support_plane = len(stationary_pts_xyz) >= 8 or int(np.sum(np.abs(bottom_y_all - min_y_floor) <= 14.0)) >= 12
    plane_a, plane_b, plane_c, tilt_deg = (
        _fit_tilted_support_plane(stationary_pts_xyz, min_y_floor)
        if has_support_plane
        else (0.0, 0.0, min_y_floor, 0.0)
    )
    med_x_s = float(np.median(wp_pos[:, 0]))
    med_z_s = float(np.median(wp_pos[:, 2]))
    y_support_mm = plane_a * med_x_s + plane_b * med_z_s + plane_c
    ground_floor_y_mm = y_support_mm if has_support_plane else (min_y_floor - 400.0)

    def _support_y_at(x_mm: float, z_mm: float) -> float:
        return plane_a * x_mm + plane_b * z_mm + plane_c

    wp_floating_frames = 0
    wp_self_motion_frames = 0
    wp_rolling_frames = 0
    hand_gap_frames = 0
    plane_desync_frames = 0
    per_frame_warnings: List[List[str]] = [[] for _ in range(n_frames)]

    # Per-object grasp-coupled + visual-initial + free-rolling rotation & rest-state inertia lock
    obj_last_rot: Dict[int, Rot] = {}
    for k_obj, obj in enumerate(scene_objs):
        iq = obj.get("initial_quat_xyzw")
        if isinstance(iq, list) and len(iq) == 4:
            try:
                obj_last_rot[k_obj] = Rot.from_quat(iq)
            except Exception:
                obj_last_rot[k_obj] = Rot.identity()
    obj_grasp_rot_offset: Dict[int, Optional[Rot]] = {}
    obj_grasp_holder: Dict[int, Optional[str]] = {}
    obj_rest_lock_pos: Dict[int, Optional[np.ndarray]] = {}
    obj_rest_lock_bbox: Dict[int, Optional[np.ndarray]] = {}

    for i, fr in enumerate(frames):
        rh_ok = _is_valid_hand_list(fr.get("rh_joints"))
        lh_ok = _is_valid_hand_list(fr.get("lh_joints"))
        rh_arr = np.asarray(fr["rh_joints"], dtype=np.float64) if rh_ok else None
        lh_arr = np.asarray(fr["lh_joints"], dtype=np.float64) if lh_ok else None
        rh_pointing = _is_pointing_gesture(rh_arr) if rh_arr is not None else False
        lh_pointing = _is_pointing_gesture(lh_arr) if lh_arr is not None else False
        rh_open = _is_open_hand_unimanual(rh_arr) if rh_arr is not None else False
        lh_open = _is_open_hand_unimanual(lh_arr) if lh_arr is not None else False

        vis_objs: List[Tuple[int, np.ndarray, np.ndarray, float, bool]] = []
        wp_on_sup = has_support_plane and (abs((wp_pos[i, 1] - wp_half[1]) - _support_y_at(wp_pos[i, 0], wp_pos[i, 2])) <= 22.0)
        vis_objs.append((0, wp_pos[i], wp_half, float(wp_vel[i]), wp_on_sup))

        for k_obj in range(1, len(scene_objs)):
            tr = scene_objs[k_obj].get("trajectory_6dof") or []
            if i < len(tr):
                st = tr[i]
                if isinstance(st, dict) and st.get("visible") and isinstance(st.get("pos"), list) and len(st["pos"]) == 3:
                    op = np.asarray(st["pos"], dtype=np.float64)
                    oh = _parse_dims(scene_objs[k_obj].get("dims_mm")) * 0.5
                    ospd = float(sec_vels[k_obj][i])
                    o_sup = has_support_plane and (abs((op[1] - oh[1]) - _support_y_at(op[0], op[2])) <= 26.0)
                    vis_objs.append((k_obj, op, oh, ospd, o_sup))

        # Determine bimanual flanking candidates FIRST (open hands ARE allowed in bimanual compression!)
        bimanual_owner: Optional[int] = None
        best_bi_score = 90.0
        obj_dists: Dict[int, Tuple[float, float]] = {}
        for k_obj, op, oh, ospd, o_sup in vis_objs:
            d_rh = _box_surface_distance_mm(rh_arr[list(FINGERTIP_AND_PALM_IDX)], op, oh) if rh_arr is not None else 1e9
            d_lh = _box_surface_distance_mm(lh_arr[list(FINGERTIP_AND_PALM_IDX)], op, oh) if lh_arr is not None else 1e9
            obj_dists[k_obj] = (d_rh, d_lh)
            if (not rh_pointing) and (not lh_pointing) and d_rh <= 45.0 and d_lh <= 45.0:
                if (not o_sup) or (ospd >= 12.0) or (d_rh <= 22.0 and d_lh <= 22.0):
                    sc = d_rh + d_lh
                    if sc < best_bi_score:
                        best_bi_score = sc
                        bimanual_owner = k_obj

        # Unimanual assignment: an open hand or pointing finger CANNOT hold an object alone,
        # AND an object resting completely stationary on the table (`o_sup` + `ospd < 12 mm/s`)
        # is TOUCHED_ON_SUPPORT rather than HELD (prevents pointing near a padlock from rotating it!).
        rh_owner: Optional[int] = bimanual_owner
        lh_owner: Optional[int] = bimanual_owner
        if bimanual_owner is None:
            best_rh_d = 45.0
            best_lh_d = 45.0
            for k_obj, op, oh, ospd, o_sup in vis_objs:
                d_rh, d_lh = obj_dists[k_obj]
                is_moving_or_lifted = (not o_sup) or (ospd >= 12.0)
                can_rh = (not rh_pointing) and (not rh_open) and is_moving_or_lifted
                can_lh = (not lh_pointing) and (not lh_open) and is_moving_or_lifted
                if can_rh and d_rh < best_rh_d:
                    best_rh_d = d_rh
                    rh_owner = k_obj
                if can_lh and d_lh < best_lh_d:
                    best_lh_d = d_lh
                    lh_owner = k_obj

        for k_obj, op, oh, ospd, o_sup in vis_objs:
            d_rh, d_lh = obj_dists[k_obj]
            held_r = (rh_owner == k_obj)
            held_l = (lh_owner == k_obj)
            is_nested = bool(
                k_obj > 0
                and i < len(scene_objs[k_obj].get("trajectory_6dof") or [])
                and scene_objs[k_obj]["trajectory_6dof"][i].pop("_nested_in_container", False)
            )

            if held_r and held_l:
                state = "HELD_BIMANUAL"
            elif held_r:
                state = "HELD_RH"
            elif held_l:
                state = "HELD_LH"
            elif is_nested:
                state = "NESTED_IN_CONTAINER"
            elif o_sup and (d_rh <= 35.0 or d_lh <= 35.0) and ospd < 15.0:
                state = "TOUCHED_ON_SUPPORT"
            elif o_sup and ospd >= 15.0:
                state = "ROLLING_ON_SUPPORT"
            elif o_sup:
                state = "RESTING_ON_SUPPORT"
            else:
                state = "UNHELD_IN_AIR"

            # Homogeneous Grasp-Coupled + Free-Rolling Rotation & Rest-State Inertia Lock (ALL objects 0..N):
            active_rot_holder = "RH" if held_r else ("LH" if held_l else None)
            holder_arr = rh_arr if active_rot_holder == "RH" else (lh_arr if active_rot_holder == "LH" else None)
            prev_r = obj_last_rot.get(k_obj, Rot.identity())
            cur_rot = prev_r
            if active_rot_holder is not None and holder_arr is not None:
                rmat = _palm_rotation_matrix(holder_arr)
                if rmat is not None:
                    r_hand = Rot.from_matrix(rmat)
                    if obj_grasp_holder.get(k_obj) != active_rot_holder or obj_grasp_rot_offset.get(k_obj) is None:
                        obj_grasp_rot_offset[k_obj] = r_hand.inv() * prev_r
                        obj_grasp_holder[k_obj] = active_rot_holder
                    cur_rot = r_hand * obj_grasp_rot_offset[k_obj]
                obj_rest_lock_pos[k_obj] = None
                obj_rest_lock_bbox[k_obj] = None
            else:
                obj_grasp_holder[k_obj] = None
                obj_grasp_rot_offset[k_obj] = None
                # Integrate visual optical-flow in-plane rotation when freely rolling/moving
                tr_k = scene_objs[k_obj].get("trajectory_6dof") if k_obj < len(scene_objs) else None
                if isinstance(tr_k, list) and i < len(tr_k) and isinstance(tr_k[i], dict):
                    frot = float(tr_k[i].get("flow_rot_deg") or 0.0)
                    if state == "ROLLING_ON_SUPPORT" and abs(frot) > 0.25:
                        cur_rot = Rot.from_euler("z", -frot, degrees=True) * prev_r

                    # Full Rest-State Inertia Lock for secondary objects resting on support:
                    # prevents micro-jitter / phantom drift when bbox_2d is stationary (< 1.5% image shift)
                    if k_obj > 0 and state in ("RESTING_ON_SUPPORT", "TOUCHED_ON_SUPPORT"):
                        bk_cur = tr_k[i].get("bbox_2d")
                        b_arr = np.asarray(bk_cur, dtype=np.float64) if (isinstance(bk_cur, list) and len(bk_cur) == 4) else None
                        if obj_rest_lock_pos.get(k_obj) is None:
                            # Project base cleanly onto the tilted support plane on rest lock
                            locked = op.copy()
                            locked[1] = _support_y_at(locked[0], locked[2]) + float(oh[1])
                            obj_rest_lock_pos[k_obj] = locked
                            obj_rest_lock_bbox[k_obj] = b_arr
                            tr_k[i]["pos"] = [round(float(v), 2) for v in locked]
                        else:
                            b_ref = obj_rest_lock_bbox.get(k_obj)
                            b_shift = float(np.max(np.abs(b_arr - b_ref))) if (b_arr is not None and b_ref is not None) else 0.0
                            if b_shift < 0.018:
                                locked = obj_rest_lock_pos[k_obj]
                                tr_k[i]["pos"] = [round(float(v), 2) for v in locked]
                            else:
                                obj_rest_lock_pos[k_obj] = op.copy()
                                obj_rest_lock_bbox[k_obj] = b_arr
                    elif k_obj > 0:
                        obj_rest_lock_pos[k_obj] = None
                        obj_rest_lock_bbox[k_obj] = None

            obj_last_rot[k_obj] = cur_rot
            q_xyzw = [round(float(v), 5) for v in cur_rot.as_quat()]

            if k_obj == 0:
                fr["wp_physics_state"] = state
                fr["workpiece_quat"] = q_xyzw
                fr["held_by"] = (
                    "BIMANUAL" if state == "HELD_BIMANUAL"
                    else ("RH" if state == "HELD_RH"
                    else ("LH" if state == "HELD_LH"
                    else ("TABLETOP" if o_sup else "UNHELD")))
                )
                if state == "ROLLING_ON_SUPPORT":
                    wp_rolling_frames += 1
                    per_frame_warnings[i].append("ROLLING_ON_SUPPORT")
                elif state == "UNHELD_IN_AIR":
                    wp_floating_frames += 1
                    per_frame_warnings[i].append("FLOATING_UNHELD_OBJECT")
                    if ospd >= 20.0:
                        wp_self_motion_frames += 1
                        per_frame_warnings[i].append("UNHELD_SELF_MOTION")
                if (rh_ok or lh_ok) and min(d_rh, d_lh) > 75.0:
                    hand_gap_frames += 1
                    per_frame_warnings[i].append("HAND_OBJECT_GAP_MISMATCH")
                if scene_objs and isinstance(scene_objs[0].get("trajectory_6dof"), list) and i < len(scene_objs[0]["trajectory_6dof"]):
                    scene_objs[0]["trajectory_6dof"][i]["physics_state"] = state
                    scene_objs[0]["trajectory_6dof"][i]["quat"] = q_xyzw
            else:
                scene_objs[k_obj]["trajectory_6dof"][i]["physics_state"] = state
                scene_objs[k_obj]["trajectory_6dof"][i]["quat"] = q_xyzw
                if abs(op[2] - wp_pos[i, 2]) > 50.0:
                    plane_desync_frames += 1
                    if "MULTI_OBJECT_PLANE_DESYNC" not in per_frame_warnings[i]:
                        per_frame_warnings[i].append("MULTI_OBJECT_PLANE_DESYNC")

        vis_ids = {x[0] for x in vis_objs}
        for k_obj in range(1, len(scene_objs)):
            if k_obj not in vis_ids:
                tr = scene_objs[k_obj].get("trajectory_6dof") or []
                if i < len(tr) and isinstance(tr[i], dict):
                    tr[i]["physics_state"] = "OFF_SCREEN"

        fr["active_warnings"] = per_frame_warnings[i]

    wp_name = str(traj.get("workpiece_name") or "Workpiece")
    warnings: List[Dict] = []
    if wp_floating_frames > 0:
        warnings.append({
            "code": "FLOATING_UNHELD_OBJECT",
            "severity": "warning",
            "object_name": wp_name,
            "frame_count": wp_floating_frames,
            "frame_ratio": round(wp_floating_frames / float(n_frames), 3),
            "detail": f"{wp_name} unheld in air without detected support on {wp_floating_frames}/{n_frames} frames",
        })
    if wp_self_motion_frames > 0:
        warnings.append({
            "code": "UNHELD_SELF_MOTION",
            "severity": "warning",
            "object_name": wp_name,
            "frame_count": wp_self_motion_frames,
            "frame_ratio": round(wp_self_motion_frames / float(n_frames), 3),
            "detail": f"{wp_name} moving (>20 mm/s) without hand contact on {wp_self_motion_frames}/{n_frames} frames",
        })
    if wp_rolling_frames > 0:
        warnings.append({
            "code": "ROLLING_ON_SUPPORT",
            "severity": "info",
            "object_name": wp_name,
            "frame_count": wp_rolling_frames,
            "frame_ratio": round(wp_rolling_frames / float(n_frames), 3),
            "detail": f"{wp_name} rolling/sliding on support plane without hand contact ({wp_rolling_frames} frames — physically allowed)",
        })
    if hand_gap_frames > 0:
        warnings.append({
            "code": "HAND_OBJECT_GAP_MISMATCH",
            "severity": "warning",
            "object_name": wp_name,
            "frame_count": hand_gap_frames,
            "frame_ratio": round(hand_gap_frames / float(n_frames), 3),
            "detail": f"Active hand(s) detached >75 mm from {wp_name} on {hand_gap_frames}/{n_frames} frames",
        })
    if plane_desync_frames > 0:
        warnings.append({
            "code": "MULTI_OBJECT_PLANE_DESYNC",
            "severity": "warning",
            "object_name": "Secondary Objects",
            "frame_count": plane_desync_frames,
            "frame_ratio": round(plane_desync_frames / float(n_frames), 3),
            "detail": f"Secondary object(s) >50 mm off primary workpiece Z-plane on {plane_desync_frames} frame-instances",
        })

    # Reproject final 3D bounding parallelepipeds (8 corners, 35-48 deg trapezoid perspective) of ALL objects
    cam_pitch_deg = float(np.clip(30.0 + tilt_deg * 0.75, 30.0, 48.0))
    _reproject_all_object_boxes_2d(traj, wp_pos, wp_half, scene_objs, d_cam_ref, cam_pitch_deg=cam_pitch_deg)

    traj["physics_warnings"] = warnings
    traj["support_plane_mm"] = {
        "detected": has_support_plane,
        "type": "tabletop" if has_support_plane else "ground_floor_fallback",
        "y_mm": round(y_support_mm, 1),
        "ground_floor_y_mm": round(ground_floor_y_mm, 1),
        "tilt_deg": tilt_deg,
        "plane_coeffs_ax_bz_c": [round(plane_a, 5), round(plane_b, 5), round(plane_c, 2)],
    }
    traj["joint_scene_alignment"] = {
        "opsis_to_praxis_shift_mm": [round(float(v), 1) for v in frame_shift_mm],
        "dense_flow_tracking": dense_flow_audit,
        "visual_initial_orientations": orientation_audit,
        "projective_2d_to_3d_instances": projective_solved,
        "obj_obj_penetrations_resolved": obj_obj_resolved,
        "hand_penetrations_resolved": hand_pen_fixed,
        "hand_kinematic_clamps": kinematic_clamps,
        "hand_coupled_frame_instances": coupled_frames,
        "warning_count": len([w for w in warnings if w["severity"] == "warning"]),
        "info_count": len([w for w in warnings if w["severity"] == "info"]),
    }
    return traj["joint_scene_alignment"]
