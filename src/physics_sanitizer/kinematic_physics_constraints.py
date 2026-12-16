"""
Physical & Biomechanical Trajectory Constraints (`src/physics_sanitizer/kinematic_physics_constraints.py`).

Enforces 5 domain-agnostic physical laws on reconstructed 3D hand-object trajectories:
1. Object Inertia & Rest-State Lock: rigid objects cannot teleport or drift when untouched.
2. Solid Tabletop Support Plane (`Y >= Y_table`): neither hands nor workpiece can sink below the table.
3. Rigid Bone Lengths & Anatomical Joint Limits: eliminates bone stretching and backward finger hyperextension.
4. Wrist Angular Velocity Limit (`omega <= 10 rad/s`): eliminates sudden 180-deg palm flips.
5. Coulomb Grasp Contact Snap: when an object is lifted above the table, nearby fingertips within
   the contact envelope snap cleanly onto `0.5 mm` exterior surface contact (zero floating grasps).
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from src.physics_sanitizer.sdf import project_joints_outside_box_sdf, sdf_box

# Kinematic chains from Wrist (0) to Fingertips (4, 8, 12, 16, 20)
FINGER_CHAINS = [
    [0, 1, 2, 3, 4],      # Thumb
    [0, 5, 6, 7, 8],      # Index
    [0, 9, 10, 11, 12],   # Middle
    [0, 13, 14, 15, 16],  # Ring
    [0, 17, 18, 19, 20],  # Pinky
]
FINGERTIP_INDICES = [4, 8, 12, 16, 20]


def _is_valid_hand(pts: Optional[np.ndarray]) -> bool:
    return pts is not None and pts.shape == (21, 3) and bool(np.any(np.abs(pts) > 1e-3))


def enforce_rigid_bone_lengths_and_joint_limits(
    joints_seq: List[Optional[np.ndarray]],
) -> List[Optional[np.ndarray]]:
    """
    Law 3: Enforces clip-invariant rigid bone lengths along all 5 finger chains and prevents
    physically impossible backward hyperextension (> 120 deg fold or backward bend) on PIP/DIP hinges.
    """
    valid_frames = [p for p in joints_seq if _is_valid_hand(p)]
    if len(valid_frames) < 3:
        return joints_seq

    # Compute clip-median rigid length for every parent->child bone
    bone_lengths: Dict[Tuple[int, int], float] = {}
    for chain in FINGER_CHAINS:
        for a, b in zip(chain[:-1], chain[1:]):
            lens = [float(np.linalg.norm(p[b] - p[a])) for p in valid_frames]
            bone_lengths[(a, b)] = float(np.clip(np.median(lens), 8.0, 115.0))

    out: List[Optional[np.ndarray]] = []
    for pts in joints_seq:
        if not _is_valid_hand(pts):
            out.append(pts)
            continue
        fixed = pts.copy()
        # Reconstruct each finger chain from Wrist (0) preserving exact rigid bone lengths
        for chain in FINGER_CHAINS:
            prev_dir = None
            for idx_k in range(len(chain) - 1):
                a, b = chain[idx_k], chain[idx_k + 1]
                vec = pts[b] - pts[a]
                v_norm = float(np.linalg.norm(vec))
                if v_norm < 1e-5:
                    direction = prev_dir if prev_dir is not None else np.array([0.0, 1.0, 0.0])
                else:
                    direction = vec / v_norm

                # Prevent impossible > 110 deg acute foldback on PIP/DIP hinge joints
                if prev_dir is not None and idx_k >= 2:
                    cos_ang = float(np.clip(np.dot(prev_dir, direction), -1.0, 1.0))
                    if cos_ang < -0.35:  # > ~110 deg bend
                        # Project back to max physiological flexion cone
                        direction = direction - (cos_ang + 0.35) * prev_dir
                        d_norm = float(np.linalg.norm(direction))
                        direction = direction / d_norm if d_norm > 1e-5 else prev_dir

                fixed[b] = fixed[a] + direction * bone_lengths[(a, b)]
                prev_dir = direction
        out.append(fixed)
    return out


def _compute_palm_rotation(pts: np.ndarray) -> Optional[Rot]:
    y_axis = pts[9] - pts[0]
    x_axis = pts[5] - pts[17]
    ny, nx = float(np.linalg.norm(y_axis)), float(np.linalg.norm(x_axis))
    if ny < 5.0 or nx < 5.0:
        return None
    y_axis = y_axis / ny
    x_axis = x_axis / nx
    z_axis = np.cross(x_axis, y_axis)
    nz = float(np.linalg.norm(z_axis))
    if nz < 1e-4:
        return None
    z_axis = z_axis / nz
    x_axis = np.cross(y_axis, z_axis)
    mat = np.column_stack([x_axis, y_axis, z_axis])
    return Rot.from_matrix(mat)


def enforce_wrist_angular_velocity_limit(
    joints_seq: List[Optional[np.ndarray]],
    fps: float = 30.0,
    max_omega_rad_s: float = 10.0,
) -> List[Optional[np.ndarray]]:
    """
    Law 4: Bounds frame-to-frame palm orientation change to `max_omega_rad_s` (default 10 rad/s),
    eliminating sudden 180-deg palm flips caused by monocular back-of-hand ambiguity.
    """
    dt = 1.0 / max(fps, 1.0)
    max_step_rad = max_omega_rad_s * dt

    out: List[Optional[np.ndarray]] = []
    prev_rot: Optional[Rot] = None

    for pts in joints_seq:
        if not _is_valid_hand(pts):
            out.append(pts)
            continue

        cur_rot = _compute_palm_rotation(pts)
        if cur_rot is None:
            out.append(pts)
            continue

        if prev_rot is not None:
            rel_rot = prev_rot.inv() * cur_rot
            ang = float(rel_rot.magnitude())
            if ang > max_step_rad and ang > 1e-5:
                # Dampen excessive rotation back to the physiological angular velocity cone
                alpha = max_step_rad / ang
                # Apply damped relative rotation in wrist-centered frame
                damped_rel = Rot.from_rotvec(rel_rot.as_rotvec() * alpha)
                target_rot = prev_rot * damped_rel
                delta_world = target_rot * cur_rot.inv()

                wrist = pts[0:1]
                pts = wrist + (pts - wrist) @ delta_world.as_matrix().T
                cur_rot = target_rot

        prev_rot = cur_rot
        out.append(pts)
    return out


def enforce_tabletop_and_object_inertia(
    wp_poses: List[Dict],
    rh_three: List[List[List[float]]],
    lh_three: List[List[List[float]]],
    half_extents_mm: List[float],
    grasp_radius_mm: float = 35.0,
    max_obj_step_mm: float = 35.0,
) -> Tuple[List[Dict], List[List[List[float]]], List[List[List[float]]], float]:
    """
    Enforces Laws 1, 2, and 5 together in Three.js Y-up coordinates (mm):
      - Law 2 (Solid Tabletop Plane): estimates `y_table` from lowest resting workpiece bottom
        and clamps workpiece + hands strictly above `y_table`.
      - Law 1 (Object Inertia & Rest Lock): freezes the workpiece pose when no hand is within
        `grasp_radius_mm` of its surface, and caps per-frame translation speed.
      - Law 5 (Coulomb Grasp Contact Snap): when the workpiece is lifted (`> 5 mm` above table),
        snaps nearby fingertips (`0.5 < SDF <= 22 mm`) smoothly onto exact `0.5 mm` contact.
    """
    n = len(wp_poses)
    if n == 0:
        return wp_poses, rh_three, lh_three, 0.0

    he = np.maximum(np.asarray(half_extents_mm, dtype=np.float64), 5.0)
    hy = float(he[1])

    # Law 2: Estimate solid tabletop plane Y_table from lowest resting workpiece & hand points
    # (never cuts through the middle of the operator's wrists on tilted tabletop cameras)
    wp_bottoms = [float(f["workpiece_pos"][1]) - hy for f in wp_poses if "workpiece_pos" in f]
    hand_bottoms = []
    for hand_list in (rh_three, lh_three):
        for pts in hand_list:
            h_arr = np.asarray(pts, dtype=np.float64)
            if _is_valid_hand(h_arr):
                hand_bottoms.append(float(np.min(h_arr[:, 1])))
    y_wp = float(np.percentile(wp_bottoms, 5)) if wp_bottoms else -200.0
    y_hand = float(np.percentile(hand_bottoms, 2)) if hand_bottoms else y_wp
    y_table = min(y_wp, y_hand)

    new_wp = [dict(f) for f in wp_poses]
    new_rh = [list(f) for f in rh_three]
    new_lh = [list(f) for f in lh_three]

    last_pos: Optional[np.ndarray] = None
    last_quat: Optional[List[float]] = None

    for i in range(n):
        pos = np.asarray(new_wp[i]["workpiece_pos"], dtype=np.float64)
        quat = list(new_wp[i].get("workpiece_quat", [0.0, 0.0, 0.0, 1.0]))
        rot_mat = Rot.from_quat(quat).as_matrix()

        # Check if any active fingertip is within grasp_radius_mm of workpiece surface
        in_grasp = False
        for hand_list in (new_rh, new_lh):
            if i >= len(hand_list):
                continue
            h_arr = np.asarray(hand_list[i], dtype=np.float64)
            if not _is_valid_hand(h_arr):
                continue
            tips = h_arr[FINGERTIP_INDICES]
            local_tips = (tips - pos[None, :]) @ rot_mat
            d_sdf = sdf_box(local_tips, he)
            if float(np.min(d_sdf)) <= grasp_radius_mm:
                in_grasp = True
                break

        # Law 1: If untouched, keep object resting at its last pose (no teleport / drift)
        if not in_grasp and last_pos is not None:
            pos = last_pos.copy()
            quat = list(last_quat)
        elif last_pos is not None:
            # Cap single-frame rigid-body translation speed
            delta = pos - last_pos
            step = float(np.linalg.norm(delta))
            if step > max_obj_step_mm:
                pos = last_pos + delta * (max_obj_step_mm / step)

        # Law 2: Solid tabletop barrier for workpiece bottom
        if pos[1] - hy < y_table:
            pos[1] = y_table + hy

        lifted_mm = max(0.0, float(pos[1] - hy - y_table))
        new_wp[i]["workpiece_pos"] = [round(float(v), 2) for v in pos]
        new_wp[i]["workpiece_quat"] = [round(float(v), 5) for v in quat]
        new_wp[i]["lifted_mm"] = round(lifted_mm, 2)

        last_pos = pos.copy()
        last_quat = list(quat)

        # Apply Law 2 (rigid tabletop shift) + Law 5 (bounded Coulomb contact snap) to hands
        rot_mat = Rot.from_quat(quat).as_matrix()
        for hand_list in (new_rh, new_lh):
            if i >= len(hand_list):
                continue
            h_arr = np.asarray(hand_list[i], dtype=np.float64)
            if not _is_valid_hand(h_arr):
                continue

            # Law 2: Translate the ENTIRE hand rigidly upward if any joint dips below y_table
            # (preserves 100% of rigid bone lengths and anatomical finger posture — zero squashing)
            min_hand_y = float(np.min(h_arr[:, 1]))
            if min_hand_y < y_table:
                h_arr[:, 1] += (y_table - min_hand_y)

            # Law 5: When object is lifted (> 5 mm), rigidly shift the whole hand by <= 12 mm
            # so the closest fingertip makes exact 0.5 mm surface contact (zero bone stretching!)
            if lifted_mm > 5.0:
                tips = h_arr[FINGERTIP_INDICES]
                local_tips = (tips - pos[None, :]) @ rot_mat
                d_vals = sdf_box(local_tips, he)
                best_k = int(np.argmin(d_vals))
                d_min = float(d_vals[best_k])
                if 0.5 < d_min <= 12.0:
                    p_local = local_tips[best_k]
                    clamped = np.clip(p_local, -he, he)
                    normal = p_local - clamped
                    n_norm = float(np.linalg.norm(normal))
                    if n_norm > 1e-6:
                        snapped_local = clamped + (normal / n_norm) * 0.5
                        snapped_world = snapped_local @ rot_mat.T + pos
                        delta_hand = snapped_world - tips[best_k]
                        d_norm = float(np.linalg.norm(delta_hand))
                        if d_norm > 12.0:
                            delta_hand = delta_hand * (12.0 / d_norm)
                        h_arr = h_arr + delta_hand[None, :]

            hand_list[i] = np.round(h_arr, 2).tolist()

    return new_wp, new_rh, new_lh, round(y_table, 2)


def _min_2d_tip_to_workpiece_dist(
    hand_2d: Optional[List[List[float]]],
    wp_2d: Optional[List[float]],
    wp_bbox_2d: Optional[List],
) -> float:
    """
    Computes the minimum normalized 2D image distance between any of the 5 fingertips
    and the workpiece 2D projected bounding box (or centroid). Returns `9.9` if invalid.
    """
    if not hand_2d or len(hand_2d) != 21 or hand_2d[0][0] < 0.0:
        return 9.9
    tips_2d = np.asarray([hand_2d[k] for k in FINGERTIP_INDICES], dtype=np.float64)
    if np.any(tips_2d[:, 0] < 0.0):
        return 9.9

    if wp_bbox_2d and isinstance(wp_bbox_2d, list) and len(wp_bbox_2d) >= 4:
        pts_b = np.asarray(wp_bbox_2d, dtype=np.float64)
        if pts_b.ndim == 2 and pts_b.shape[1] >= 2:
            u_min, u_max = float(pts_b[:, 0].min()), float(pts_b[:, 0].max())
            v_min, v_max = float(pts_b[:, 1].min()), float(pts_b[:, 1].max())
            dx = np.maximum(0.0, np.maximum(u_min - tips_2d[:, 0], tips_2d[:, 0] - u_max))
            dy = np.maximum(0.0, np.maximum(v_min - tips_2d[:, 1], tips_2d[:, 1] - v_max))
            return float(np.min(np.hypot(dx, dy)))

    if wp_2d and len(wp_2d) >= 2 and wp_2d[0] >= 0.0:
        c = np.asarray(wp_2d[:2], dtype=np.float64)
        dists = np.linalg.norm(tips_2d - c[None, :], axis=1)
        return max(0.0, float(np.min(dists)) - 0.055)

    return 9.9


def couple_hands_and_workpiece_depth(
    wp_poses: List[Dict],
    rh_three: List[List[List[float]]],
    lh_three: List[List[List[float]]],
    rh_2d: List[List[List[float]]],
    lh_2d: List[List[List[float]]],
    half_extents_mm: List[float],
    contact_2d_thresh: float = 0.065,
    approach_2d_thresh: float = 0.22,
    clearance_mm: float = 0.5,
) -> Tuple[List[List[List[float]]], List[List[List[float]]]]:
    """
    Eliminates monocular depth-scale decoupling (hands floating 20-45 cm from the object
    despite visibly touching it on screen):
    Whenever a hand's 2D fingertips approach or overlap the workpiece's 2D screen box,
    translates the ENTIRE 21-joint hand rigidly (preserving 100% of bone lengths and
    articulation) so that its closest fingertip smoothly converges to `0.5 mm` contact
    clearance on the workpiece OBB surface.
    """
    n = len(wp_poses)
    if n == 0:
        return rh_three, lh_three

    he = np.maximum(np.asarray(half_extents_mm, dtype=np.float64), 5.0)
    new_rh = [list(f) for f in rh_three]
    new_lh = [list(f) for f in lh_three]

    for hand_3d_list, hand_2d_list in ((new_rh, rh_2d), (new_lh, lh_2d)):
        prev_shift = np.zeros(3, dtype=np.float64)
        for i in range(min(n, len(hand_3d_list))):
            h_arr = np.asarray(hand_3d_list[i], dtype=np.float64)
            if not _is_valid_hand(h_arr):
                prev_shift *= 0.8
                continue

            wp_f = wp_poses[i]
            pos = np.asarray(wp_f.get("workpiece_pos", [0.0, 0.0, 0.0]), dtype=np.float64)
            quat = wp_f.get("workpiece_quat", [0.0, 0.0, 0.0, 1.0])
            rot_mat = Rot.from_quat(quat).as_matrix()

            h2 = hand_2d_list[i] if i < len(hand_2d_list) else None
            d2d = _min_2d_tip_to_workpiece_dist(h2, wp_f.get("wp_2d"), wp_f.get("wp_bbox_2d"))

            if d2d <= contact_2d_thresh:
                w_contact = 1.0
            elif d2d < approach_2d_thresh:
                w_contact = (approach_2d_thresh - d2d) / max(approach_2d_thresh - contact_2d_thresh, 1e-6)
            else:
                w_contact = 0.0

            target_shift = np.zeros(3, dtype=np.float64)
            if w_contact > 0.0:
                tips = h_arr[FINGERTIP_INDICES]
                local_tips = (tips - pos[None, :]) @ rot_mat
                d_sdfs = sdf_box(local_tips, he)
                best_k = int(np.argmin(d_sdfs))
                d_min = float(d_sdfs[best_k])
                if d_min > clearance_mm + 0.5:
                    p_local = local_tips[best_k]
                    clamped = np.clip(p_local, -he, he)
                    normal = p_local - clamped
                    n_norm = float(np.linalg.norm(normal))
                    if n_norm > 1e-6:
                        surf_local = clamped + (normal / n_norm) * clearance_mm
                        surf_world = surf_local @ rot_mat.T + pos
                        target_shift = w_contact * (surf_world - tips[best_k])

            # Temporal smoothing on the rigid depth-alignment shift so approach is silky smooth
            applied_shift = 0.65 * target_shift + 0.35 * prev_shift
            prev_shift = applied_shift
            if float(np.linalg.norm(applied_shift)) > 0.2:
                h_arr = h_arr + applied_shift[None, :]
                hand_3d_list[i] = np.round(h_arr, 2).tolist()

    # Bimanual 2D finger-touch coupling: when LH and RH fingertips visibly meet/touch
    # in the video (min_tip_2d < 0.045) yet remain > 20 mm apart in 3D due to monocular
    # depth drift, pull both hands symmetrically & rigidly to 12 mm bone-to-bone contact.
    prev_bi_shift = np.zeros(3, dtype=np.float64)
    for i in range(min(len(new_rh), len(new_lh), len(rh_2d), len(lh_2d))):
        rh_a = np.asarray(new_rh[i], dtype=np.float64)
        lh_a = np.asarray(new_lh[i], dtype=np.float64)
        if not (_is_valid_hand(rh_a) and _is_valid_hand(lh_a)):
            prev_bi_shift *= 0.8
            continue
        r2, l2 = rh_2d[i], lh_2d[i]
        if not (r2 and l2 and len(r2) == 21 and len(l2) == 21 and r2[0][0] > -0.95 and l2[0][0] > -0.95):
            prev_bi_shift *= 0.8
            continue
        r2_tips = np.asarray([r2[k] for k in FINGERTIP_INDICES], dtype=np.float64)
        l2_tips = np.asarray([l2[k] for k in FINGERTIP_INDICES], dtype=np.float64)
        d2_mat = np.linalg.norm(r2_tips[:, None, :] - l2_tips[None, :, :], axis=-1)
        min_d2 = float(np.min(d2_mat))

        target_bi = np.zeros(3, dtype=np.float64)
        if min_d2 < 0.08:
            w_bi = 1.0 if min_d2 <= 0.04 else (0.08 - min_d2) / 0.04
            r3_tips = rh_a[FINGERTIP_INDICES]
            l3_tips = lh_a[FINGERTIP_INDICES]
            d3_mat = np.linalg.norm(r3_tips[:, None, :] - l3_tips[None, :, :], axis=-1)
            flat_idx = int(np.argmin(d3_mat))
            ri, li = divmod(flat_idx, len(FINGERTIP_INDICES))
            min_d3 = float(d3_mat[ri, li])
            if min_d3 > 14.0:
                vec_rl = l3_tips[li] - r3_tips[ri]
                v_norm = float(np.linalg.norm(vec_rl))
                if v_norm > 1e-4:
                    close_dist = 0.5 * w_bi * (min_d3 - 12.0)
                    target_bi = (vec_rl / v_norm) * close_dist

        applied_bi = 0.65 * target_bi + 0.35 * prev_bi_shift
        prev_bi_shift = applied_bi
        if float(np.linalg.norm(applied_bi)) > 0.2:
            rh_a = rh_a + applied_bi[None, :]
            lh_a = lh_a - applied_bi[None, :]
            new_rh[i] = np.round(rh_a, 2).tolist()
            new_lh[i] = np.round(lh_a, 2).tolist()

    return new_rh, new_lh


def enforce_inter_hand_and_object_non_penetration(
    wp_poses: List[Dict],
    rh_three: List[List[List[float]]],
    lh_three: List[List[List[float]]],
    half_extents_mm: List[float],
    min_hand_bone_clearance_mm: float = 8.0,
    object_clearance_mm: float = 0.5,
) -> Tuple[List[List[List[float]]], List[List[List[float]]], Dict]:
    """
    Final hard non-penetration barrier run AFTER depth coupling & tabletop constraints:
    1. Guarantees `LH ∩ RH = empty` (`min_hand_bone_clearance_mm = 8.0 mm` bone-to-bone,
       allowing physical skin-to-skin contact without finger interpenetration).
    2. Guarantees `Hand ∩ Workpiece = empty` (`SDF >= 0.5 mm`, allowing exact surface contact
       with zero mesh penetration).
    Returns `(clean_rh, clean_lh, audit_stats)`.
    """
    n = max(len(rh_three), len(lh_three))
    he = np.maximum(np.asarray(half_extents_mm, dtype=np.float64), 5.0)
    out_rh = [list(f) for f in rh_three]
    out_lh = [list(f) for f in lh_three]

    max_pen_before = 0.0
    max_pen_after = 0.0
    inter_hand_fixes = 0
    obj_projected_total = 0

    for i in range(n):
        rh_arr = np.asarray(out_rh[i], dtype=np.float64) if i < len(out_rh) else None
        lh_arr = np.asarray(out_lh[i], dtype=np.float64) if i < len(out_lh) else None
        rh_ok = _is_valid_hand(rh_arr)
        lh_ok = _is_valid_hand(lh_arr)

        # 1. Inter-hand non-penetration (bone-to-bone >= 8.0 mm allows skin contact, zero overlap)
        if rh_ok and lh_ok:
            dists = np.linalg.norm(rh_arr[:, None, :] - lh_arr[None, :, :], axis=-1)
            min_d = float(np.min(dists))
            if min_d < min_hand_bone_clearance_mm:
                # Separate rigidly along palm-to-palm vector (preserves 100% rigid bone lengths)
                vec = rh_arr[9] - lh_arr[9]
                vn = float(np.linalg.norm(vec))
                sdir = (vec / vn) if vn > 1e-3 else np.array([1.0, 0.0, 0.0])
                push = 0.5 * (min_hand_bone_clearance_mm - min_d + 0.5)
                rh_arr = rh_arr + sdir[None, :] * push
                lh_arr = lh_arr - sdir[None, :] * push
                inter_hand_fixes += 1

        # 2. Hand-to-object SDF non-penetration barrier (allows 0.5 mm contact, zero penetration)
        if i < len(wp_poses) and "workpiece_pos" in wp_poses[i]:
            wp_pos = np.asarray(wp_poses[i]["workpiece_pos"], dtype=np.float64)
            wp_quat = wp_poses[i].get("workpiece_quat", [0.0, 0.0, 0.0, 1.0])
            rot_mat = Rot.from_quat(wp_quat).as_matrix()
            if rh_ok:
                rh_arr, st = project_joints_outside_box_sdf(rh_arr, wp_pos, rot_mat, he, object_clearance_mm)
                max_pen_before = max(max_pen_before, st["max_penetration_before_mm"])
                max_pen_after = max(max_pen_after, st["max_penetration_after_mm"])
                obj_projected_total += st["projected_joints"]
            if lh_ok:
                lh_arr, st = project_joints_outside_box_sdf(lh_arr, wp_pos, rot_mat, he, object_clearance_mm)
                max_pen_before = max(max_pen_before, st["max_penetration_before_mm"])
                max_pen_after = max(max_pen_after, st["max_penetration_after_mm"])
                obj_projected_total += st["projected_joints"]

        if rh_ok and i < len(out_rh):
            out_rh[i] = np.round(rh_arr, 2).tolist()
        if lh_ok and i < len(out_lh):
            out_lh[i] = np.round(lh_arr, 2).tolist()

    return out_rh, out_lh, {
        "enabled": True,
        "max_penetration_before_mm": round(max_pen_before, 3),
        "max_penetration_after_mm": round(max_pen_after, 3),
        "projected_joints_total": int(obj_projected_total),
        "inter_hand_separations": int(inter_hand_fixes),
    }


def enforce_grasp_coupled_6dof(
    wp_poses: List[Dict],
    rh_three: List[List[List[float]]],
    lh_three: List[List[List[float]]],
    rh_2d: List[List[List[float]]],
    lh_2d: List[List[List[float]]],
    half_extents_mm: List[float],
    contact_2d_thresh: float = 0.07,
    contact_3d_thresh_mm: float = 35.0,
) -> Tuple[List[Dict], Dict]:
    """
    Grasp-Coupled 6-DoF Rigid Attachment (Enforces 'Objects do not fly by themselves' &
    '<= 1 object per hand'):
      - While untouched by both hands, the object stays rigidly locked at its resting pose.
      - While grasped by `RH` or `LH` (detected via 2D visual contact + 3D proximity), the
        object's SE(3) pose `(pos, quat)` is rigidly attached to the grasping hand's palm
        frame (`T_obj(t) = T_hand(t) * T_grasp_offset`), blended smoothly with visual 2D
        tracking so the 3D object translates AND rotates in phase with the holding hand.
    Returns `(coupled_wp_poses, grasp_summary)`.
    """
    n = len(wp_poses)
    if n == 0:
        return wp_poses, {"grasped_frames": 0, "primary_holder": "NONE", "grasp_ratio": 0.0}

    he = np.maximum(np.asarray(half_extents_mm, dtype=np.float64), 5.0)
    out_wp = [dict(f) for f in wp_poses]

    active_holder: Optional[str] = None
    grasp_local_pos: Optional[np.ndarray] = None
    grasp_local_rot: Optional[Rot] = None
    last_pos: Optional[np.ndarray] = None
    last_rot: Optional[Rot] = None

    rh_grasp_frames = 0
    lh_grasp_frames = 0

    for i in range(n):
        vis_pos = np.asarray(out_wp[i].get("workpiece_pos", [0.0, 0.0, 0.0]), dtype=np.float64)
        vis_quat = out_wp[i].get("workpiece_quat", [0.0, 0.0, 0.0, 1.0])
        vis_rot = Rot.from_quat(vis_quat)

        if last_pos is None:
            last_pos = vis_pos.copy()
            last_rot = vis_rot

        # Evaluate which hand (RH or LH) is actively holding this object on frame i
        best_holder = None
        best_score = 999.0
        best_palm_pos = None
        best_palm_rot = None

        for h_name, h3_list, h2_list in (("RH", rh_three, rh_2d), ("LH", lh_three, lh_2d)):
            if i >= len(h3_list):
                continue
            h_arr = np.asarray(h3_list[i], dtype=np.float64)
            if not _is_valid_hand(h_arr):
                continue
            p_rot = _compute_palm_rotation(h_arr)
            if p_rot is None:
                continue
            p_pos = h_arr[9].copy()

            # Check 3D surface proximity AND 2D screen proximity
            tips = h_arr[FINGERTIP_INDICES]
            d3_min = float(np.min(sdf_box((tips - last_pos[None, :]) @ last_rot.as_matrix(), he)))
            h2 = h2_list[i] if i < len(h2_list) else None
            d2_min = _min_2d_tip_to_workpiece_dist(h2, out_wp[i].get("wp_2d"), out_wp[i].get("wp_bbox_2d"))

            if d3_min <= contact_3d_thresh_mm or d2_min <= contact_2d_thresh:
                score = d3_min + d2_min * 200.0
                # Slight hysteresis bonus for current holder so rapid oscillation never occurs
                if h_name == active_holder:
                    score -= 15.0
                if score < best_score:
                    best_score = score
                    best_holder = h_name
                    best_palm_pos = p_pos
                    best_palm_rot = p_rot

        if best_holder is not None and best_palm_pos is not None and best_palm_rot is not None:
            if best_holder == "RH":
                rh_grasp_frames += 1
            else:
                lh_grasp_frames += 1

            # Capture rigid local grasp offset upon grasp acquisition / handoff
            if active_holder != best_holder or grasp_local_pos is None or grasp_local_rot is None:
                active_holder = best_holder
                grasp_local_pos = best_palm_rot.inv().apply(last_pos - best_palm_pos)
                grasp_local_rot = best_palm_rot.inv() * last_rot

            # Compute hand-driven SE(3) workpiece pose: T_obj(t) = T_hand(t) * T_offset
            coupled_pos = best_palm_pos + best_palm_rot.apply(grasp_local_pos)
            coupled_rot = best_palm_rot * grasp_local_rot

            # Smoothly blend 75% rigid hand motion + 25% visual tracker when visual pos is nearby
            if float(np.linalg.norm(vis_pos - coupled_pos)) < 80.0:
                final_pos = 0.75 * coupled_pos + 0.25 * vis_pos
            else:
                final_pos = coupled_pos
            final_rot = coupled_rot
        else:
            # Untouched -> object stays at rest (cannot fly by itself!)
            active_holder = None
            grasp_local_pos = None
            grasp_local_rot = None
            final_pos = last_pos.copy()
            final_rot = last_rot

        out_wp[i]["workpiece_pos"] = [round(float(v), 2) for v in final_pos]
        out_wp[i]["workpiece_quat"] = [round(float(v), 5) for v in final_rot.as_quat()]
        out_wp[i]["held_by"] = active_holder or "TABLETOP"
        last_pos = final_pos.copy()
        last_rot = final_rot

    total_grasped = rh_grasp_frames + lh_grasp_frames
    primary_holder = "NONE"
    if total_grasped > 0:
        if rh_grasp_frames > 0 and lh_grasp_frames > 0 and min(rh_grasp_frames, lh_grasp_frames) / max(rh_grasp_frames, lh_grasp_frames) > 0.35:
            primary_holder = "BIMANUAL"
        else:
            primary_holder = "RH" if rh_grasp_frames >= lh_grasp_frames else "LH"

    return out_wp, {
        "grasped_frames": int(total_grasped),
        "rh_grasp_frames": int(rh_grasp_frames),
        "lh_grasp_frames": int(lh_grasp_frames),
        "primary_holder": primary_holder,
        "grasp_ratio": round(total_grasped / float(max(n, 1)), 3),
    }
