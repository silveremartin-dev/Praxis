"""Unit tests for Grasp-Coupled 6-DoF and DynamicSceneObjectRegistry."""

import numpy as np

from src.dynamics.scene_object_registry import DynamicSceneObjectRegistry, infer_role_and_function
from src.physics_sanitizer.kinematic_physics_constraints import enforce_grasp_coupled_6dof


def _hand_at(offset: np.ndarray) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float64)
    for f_i, x_off in enumerate([-30.0, -15.0, 0.0, 15.0, 30.0]):
        base = 1 + f_i * 4
        for seg in range(4):
            pts[base + seg] = [x_off, (seg + 1) * 25.0, 0.0]
    return pts + offset[None, :]


def test_grasp_coupled_6dof_moves_object_with_grasping_hand_and_locks_when_released():
    he = [20.0, 20.0, 20.0]
    # 6 frames: frames 0..3 RH grasps object and lifts it +120 mm along Y; frames 4..5 RH lets go
    wp = [
        {"workpiece_pos": [0.0, 100.0, 0.0], "workpiece_quat": [0.0, 0.0, 0.0, 1.0], "wp_2d": [0.5, 0.5]}
        for _ in range(6)
    ]
    rh_3d = [
        _hand_at(np.array([0.0, 0.0, 0.0])).tolist(),
        _hand_at(np.array([0.0, 40.0, 0.0])).tolist(),
        _hand_at(np.array([0.0, 80.0, 0.0])).tolist(),
        _hand_at(np.array([0.0, 120.0, 0.0])).tolist(),
        _hand_at(np.array([300.0, 120.0, 0.0])).tolist(),  # released
        _hand_at(np.array([350.0, 120.0, 0.0])).tolist(),  # released
    ]
    lh_3d = [[[0.0, 0.0, 0.0]] * 21 for _ in range(6)]
    rh_2d = [[[0.5, 0.5]] * 21 for _ in range(4)] + [[[0.85, 0.85]] * 21 for _ in range(2)]
    lh_2d = [[[-1.0, -1.0]] * 21 for _ in range(6)]

    out_wp, summary = enforce_grasp_coupled_6dof(wp, rh_3d, lh_3d, rh_2d, lh_2d, he)
    assert summary["primary_holder"] == "RH"
    assert summary["grasped_frames"] == 4
    # Object moved up significantly in phase with RH during frames 0..3
    assert out_wp[3]["workpiece_pos"][1] > out_wp[0]["workpiece_pos"][1] + 70.0
    # Once released on frames 4..5, object stayed locked at frame 3 resting position
    assert out_wp[4]["workpiece_pos"] == out_wp[3]["workpiece_pos"]
    assert out_wp[5]["workpiece_pos"] == out_wp[3]["workpiece_pos"]


def test_dynamic_scene_object_registry_tracks_primary_and_secondary_objects():
    role, fn = infer_role_and_function("WD-40 Aerosol Spray Can")
    assert role == "container"
    assert "dispensing" in fn

    n = 15
    rh_3d = [_hand_at(np.array([80.0, 0.0, 0.0])).tolist() for _ in range(n)]
    lh_3d = [_hand_at(np.array([-80.0, 0.0, 0.0])).tolist() for _ in range(n)]
    rh_2d = [[[0.65, 0.5]] * 21 for _ in range(n)]
    lh_2d = [[[0.35, 0.5]] * 21 for _ in range(n)]

    reg = DynamicSceneObjectRegistry(allow_web_lookup=False)
    records = reg.build_registry(
        video_path="",
        fps=30.0,
        n_frames=n,
        primary_name="WD-40 Aerosol Spray Can",
        primary_dims_mm=[66.0, 66.0, 200.0],
        primary_mass_g=380.0,
        primary_material="tinplate_steel",
        primary_obj_url="/data/models/test.obj",
        rh_3d=rh_3d,
        lh_3d=lh_3d,
        rh_2d=rh_2d,
        lh_2d=lh_2d,
        grasp_summary={"primary_holder": "RH"},
        secondary_hints=["Ceramic Mug"],
    )
    assert len(records) == 2
    assert records[0].held_by == "RH"
    assert records[1].held_by == "LH"
    assert records[1].mass_g == 310.0
    assert len(records[1].trajectory_6dof) == n


def test_multi_interval_reentry_and_distinct_hsv_objects_never_mixed():
    from src.dynamics.florence2_detector import _compute_crop_hsv_hist, group_detections_into_object_tracks

    blue_crop = np.full((60, 60, 3), (220, 40, 20), dtype=np.uint8)
    red_crop = np.full((60, 60, 3), (20, 40, 220), dtype=np.uint8)
    h_blue = _compute_crop_hsv_hist(blue_crop)
    h_red = _compute_crop_hsv_hist(red_crop)

    # Blue can appears at t=0s & 2s, leaves, then returns at t=8s & 10s (2 intervals!)
    # Red can (same generic label "can") appears at t=4s -> MUST NOT be mixed with blue can!
    frame_dets = [
        {"frame_idx": 0,   "detections": [{"label": "can", "bbox": [100, 100, 160, 200], "area": 6000, "hsv_hist": h_blue, "crop_jpeg": b"b1"}]},
        {"frame_idx": 60,  "detections": [{"label": "can", "bbox": [105, 100, 165, 200], "area": 6000, "hsv_hist": h_blue, "crop_jpeg": b"b2"}]},
        {"frame_idx": 120, "detections": [{"label": "can", "bbox": [300, 100, 360, 200], "area": 6000, "hsv_hist": h_red,  "crop_jpeg": b"r1"}]},
        {"frame_idx": 240, "detections": [{"label": "can", "bbox": [120, 110, 180, 210], "area": 6000, "hsv_hist": h_blue, "crop_jpeg": b"b3"}]},
        {"frame_idx": 300, "detections": [{"label": "can", "bbox": [125, 110, 185, 210], "area": 6000, "hsv_hist": h_blue, "crop_jpeg": b"b4"}]},
    ]
    tracks = group_detections_into_object_tracks(frame_dets, fps=30.0, reentry_gap_sec=3.5)
    assert len(tracks) == 2  # Blue can and Red can strictly separated!
    blue_tr = tracks[0]
    assert len(blue_tr["intervals"]) == 2
    assert blue_tr["intervals"][0]["t_in"] == 0.0 and blue_tr["intervals"][0]["t_out"] == 2.0
    assert blue_tr["intervals"][1]["t_in"] == 8.0 and blue_tr["intervals"][1]["t_out"] == 10.0
    assert len(blue_tr["multi_angle_crops"]) == 4
