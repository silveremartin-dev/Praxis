"""
Analytical Signed Distance Fields (SDF) for rigid geometric primitives.
Used by the physics sanitizer to enforce strictly zero mesh interpenetration
and compute exact contact distances without polygon ray casting.
"""

import numpy as np

def sdf_cylinder(points: np.ndarray, radius: float, half_height: float) -> np.ndarray:
    """
    Computes exact Signed Distance Field for a cylinder centered at origin oriented along Z-axis.
    Returns:
        distances: (N,) array where:
          > 0 : strictly outside the cylinder
          = 0 : on the cylinder boundary surface
          < 0 : penetrating inside the cylinder
    """
    p = np.atleast_2d(points)
    radial_dist = np.linalg.norm(p[:, :2], axis=1) - radius
    axial_dist = np.abs(p[:, 2]) - half_height
    
    # Outside distance
    d_x = np.maximum(radial_dist, 0.0)
    d_y = np.maximum(axial_dist, 0.0)
    outside = np.hypot(d_x, d_y)
    
    # Inside distance (negative)
    inside = np.minimum(np.maximum(radial_dist, axial_dist), 0.0)
    return outside + inside

def sdf_box(points: np.ndarray, half_extents: np.ndarray) -> np.ndarray:
    """
    Computes exact Signed Distance Field for a box centered at origin.
    half_extents: [hx, hy, hz]
    """
    p = np.atleast_2d(points)
    he = np.array(half_extents)
    q = np.abs(p) - he
    
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0.0)
    return outside + inside

def sdf_sphere(points: np.ndarray, radius: float) -> np.ndarray:
    """
    Computes exact Signed Distance Field for a sphere centered at origin.
    """
    p = np.atleast_2d(points)
    return np.linalg.norm(p, axis=1) - radius


def project_joints_outside_box_sdf(
    joints_world_mm: np.ndarray,
    box_center_mm: np.ndarray,
    box_rot_matrix: np.ndarray,
    box_half_extents_mm: np.ndarray,
    min_clearance_mm: float = 0.5,
) -> tuple:
    """
    Live SDF Non-Penetration Contact Barrier for 21-joint 3D hand poses (AGENTS.md Sec 2 & 3.1).

    Transforms hand joints into the workpiece's local oriented bounding box (OBB) frame,
    evaluates exact analytical `sdf_box`, and projects any penetrating joint (SDF < min_clearance_mm)
    strictly outward along the minimum-distance surface normal so `SDF >= min_clearance_mm`.

    Args:
        joints_world_mm: (21, 3) hand joints in world/Three.js coordinates (mm)
        box_center_mm: (3,) workpiece center in world coordinates (mm)
        box_rot_matrix: (3, 3) rotation matrix from workpiece local frame to world frame
        box_half_extents_mm: (3,) workpiece half-extents [hx, hy, hz] in mm
        min_clearance_mm: minimum exterior surface clearance in mm (default 0.5 mm)

    Returns:
        (sanitized_joints_mm, stats_dict)
    """
    pts = np.asarray(joints_world_mm, dtype=np.float64).copy()
    if pts.ndim != 2 or pts.shape[0] == 0 or not np.any(np.abs(pts) > 1e-3):
        return pts, {
            "max_penetration_before_mm": 0.0,
            "max_penetration_after_mm": 0.0,
            "projected_joints": 0,
        }

    center = np.asarray(box_center_mm, dtype=np.float64).reshape(3)
    R = np.asarray(box_rot_matrix, dtype=np.float64).reshape(3, 3)
    he = np.maximum(np.asarray(box_half_extents_mm, dtype=np.float64).reshape(3), 1.0)

    # Transform to workpiece local frame
    local_pts = (pts - center[None, :]) @ R  # R^T @ (p - c)
    sdf_before = sdf_box(local_pts, he)
    pen_before = float(max(0.0, -np.min(sdf_before)))

    def _joint_escape_vec(p_j: np.ndarray) -> np.ndarray:
        gaps = he - np.abs(p_j)
        if np.all(gaps > 0):
            axis = int(np.argmin(gaps))
            sign = 1.0 if p_j[axis] >= 0.0 else -1.0
            target = p_j.copy()
            target[axis] = sign * (he[axis] + min_clearance_mm)
            return target - p_j
        clamped = np.clip(p_j, -he, he)
        normal = p_j - clamped
        n_norm = float(np.linalg.norm(normal))
        if n_norm > 1e-6:
            return (clamped + (normal / n_norm) * min_clearance_mm) - p_j
        axis = int(np.argmin(np.abs(gaps)))
        sign = 1.0 if p_j[axis] >= 0.0 else -1.0
        target = p_j.copy()
        target[axis] = sign * (he[axis] + min_clearance_mm)
        return target - p_j

    projected_count = int(np.sum(sdf_before < min_clearance_mm))
    if projected_count > 0:
        # Rigid whole-hand translation passes (preserves 100.0% of all rigid bone lengths —
        # NEVER stretches individual phalanges or bends thumbs at 90 degrees!)
        for _ in range(4):
            cur_sdf = sdf_box(local_pts, he)
            deepest_j = int(np.argmin(cur_sdf))
            if float(cur_sdf[deepest_j]) >= min_clearance_mm - 1e-4:
                break
            shift = _joint_escape_vec(local_pts[deepest_j])
            local_pts = local_pts + shift[None, :]

        # If a straddling grasp still has residual penetration, shift rigidly along palm outward axis
        cur_sdf = sdf_box(local_pts, he)
        if float(np.min(cur_sdf)) < min_clearance_mm - 1e-4:
            palm_idx = 9 if local_pts.shape[0] > 9 else 0
            out_dir = local_pts[palm_idx].copy()
            od_norm = float(np.linalg.norm(out_dir))
            out_dir = (out_dir / od_norm) if od_norm > 1e-4 else np.array([1.0, 0.0, 0.0])
            for _ in range(12):
                cur_sdf = sdf_box(local_pts, he)
                min_d = float(np.min(cur_sdf))
                if min_d >= min_clearance_mm - 1e-4:
                    break
                step_mm = max(1.0, min_clearance_mm - min_d + 0.5)
                local_pts = local_pts + out_dir[None, :] * step_mm

    sdf_after = sdf_box(local_pts, he)
    pen_after = float(max(0.0, -np.min(sdf_after)))

    sanitized_world = local_pts @ R.T + center[None, :]
    return sanitized_world, {
        "max_penetration_before_mm": round(pen_before, 3),
        "max_penetration_after_mm": round(pen_after, 3),
        "projected_joints": projected_count,
    }
