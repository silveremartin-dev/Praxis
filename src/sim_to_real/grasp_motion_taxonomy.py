"""
Dexterous Grasp & Motion Taxonomy based on DexGraspNet & Anthropomorphic Kinematics.
Provides parameterized canonical hand poses and smooth minimum-jerk trajectory interpolators.
Taxonomy:
- RESTING_PHYSIOLOGICAL: Natural resting posture (semi-flexed MCP 20 deg, PIP 30 deg, thumb adducted)
- PRECISION_PINCH: Thumb & Index pad-to-pad opposition (DexGraspNet ID 01)
- POWER_CYLINDER: Deep flexion wrap around tool/handle (DexGraspNet ID 02)
- PALMAR_CRADLE: Open palm cupped for workpiece support (DexGraspNet ID 03)
- LATERAL_KEY: Thumb pad against lateral index middle phalanx (DexGraspNet ID 04)
"""

import numpy as np
import torch

# 15 MANO joint rotations (each 3 DoF: flexion, spread, twist) = 45 DoF
# Joints order in MANO:
# Index: 0, 1, 2 (MCP, PIP, DIP) -> dims 0:9
# Middle: 3, 4, 5 -> dims 9:18
# Pinky: 6, 7, 8 -> dims 18:27
# Ring: 9, 10, 11 -> dims 27:36
# Thumb: 12, 13, 14 -> dims 36:45

CANONICAL_POSES = {
    "RESTING_PHYSIOLOGICAL": {
        # Natural relaxed semi-flexion
        "pose": np.array([
            0.35, 0.05, 0.0,  0.45, 0.0, 0.0,  0.25, 0.0, 0.0,   # Index
            0.38, 0.00, 0.0,  0.50, 0.0, 0.0,  0.28, 0.0, 0.0,   # Middle
            0.42, -0.06, 0.0, 0.55, 0.0, 0.0,  0.30, 0.0, 0.0,   # Pinky
            0.40, -0.03, 0.0, 0.52, 0.0, 0.0,  0.30, 0.0, 0.0,   # Ring
            0.30, 0.35, 0.25, 0.25, 0.10, 0.0,  0.20, 0.0, 0.0,   # Thumb
        ], dtype=np.float32)
    },
    "PRECISION_PINCH": {
        # Thumb & Index pad-to-pad opposition for fine manipulation
        "pose": np.array([
            0.70, -0.05, 0.0, 0.85, 0.0, 0.0,  0.45, 0.0, 0.0,   # Index
            1.10, 0.00, 0.0,  1.20, 0.0, 0.0,  0.60, 0.0, 0.0,   # Middle (curled back)
            1.25, -0.05, 0.0, 1.35, 0.0, 0.0,  0.70, 0.0, 0.0,   # Pinky
            1.20, -0.02, 0.0, 1.30, 0.0, 0.0,  0.65, 0.0, 0.0,   # Ring
            0.55, -0.50, 0.40, 0.45, 0.15, 0.0, 0.35, 0.0, 0.0,   # Thumb opposing index
        ], dtype=np.float32)
    },
    "POWER_CYLINDER": {
        # Full cylindrical power wrap (holding heavy cylinder or lock body)
        "pose": np.array([
            0.85, 0.08, 0.0,  1.10, 0.0, 0.0,  0.75, 0.0, 0.0,   # Index
            0.90, 0.00, 0.0,  1.15, 0.0, 0.0,  0.80, 0.0, 0.0,   # Middle
            0.95, -0.10, 0.0, 1.20, 0.0, 0.0,  0.85, 0.0, 0.0,   # Pinky
            0.92, -0.05, 0.0, 1.18, 0.0, 0.0,  0.82, 0.0, 0.0,   # Ring
            0.50, 0.65, 0.45, 0.40, 0.20, 0.0,  0.30, 0.0, 0.0,   # Thumb wrapping around
        ], dtype=np.float32)
    },
    "PALMAR_CRADLE": {
        # Cup-shaped palmar support from below
        "pose": np.array([
            0.25, 0.12, 0.0,  0.35, 0.0, 0.0,  0.20, 0.0, 0.0,   # Index
            0.25, 0.00, 0.0,  0.35, 0.0, 0.0,  0.20, 0.0, 0.0,   # Middle
            0.30, -0.14, 0.0, 0.40, 0.0, 0.0,  0.22, 0.0, 0.0,   # Pinky
            0.28, -0.08, 0.0, 0.38, 0.0, 0.0,  0.22, 0.0, 0.0,   # Ring
            0.20, 0.30, 0.15, 0.18, 0.05, 0.0,  0.15, 0.0, 0.0,   # Thumb
        ], dtype=np.float32)
    }
}

def interpolate_minimum_jerk(pose_start, pose_end, num_frames):
    """
    Computes a C^2 smooth biological minimum-jerk trajectory between two poses.
    s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5, tau in [0, 1].
    Guarantees zero velocity and zero acceleration at boundaries.
    """
    trajectory = []
    for t in range(num_frames):
        tau = float(t) / max(1, num_frames - 1)
        s = 10.0 * (tau ** 3) - 15.0 * (tau ** 4) + 6.0 * (tau ** 5)
        pose_t = (1.0 - s) * pose_start + s * pose_end
        trajectory.append(pose_t)
    return np.array(trajectory)

def generate_multi_pose_sequence(pose_sequence_keys, frames_per_transition=30):
    """
    Generates a continuous multi-segment hand animation trajectory across multiple key poses.
    """
    full_trajectory = []
    for i in range(len(pose_sequence_keys) - 1):
        k_start = pose_sequence_keys[i]
        k_end = pose_sequence_keys[i + 1]
        p_start = CANONICAL_POSES[k_start]["pose"]
        p_end = CANONICAL_POSES[k_end]["pose"]
        segment = interpolate_minimum_jerk(p_start, p_end, frames_per_transition)
        if i > 0:
            segment = segment[1:] # avoid duplicate boundary frame
        full_trajectory.append(segment)
    return np.concatenate(full_trajectory, axis=0)
