"""Unit tests for Joint Scene Frame Alignment, Grasp-Depth Coupling & Physical Sanity Warnings."""

import numpy as np

from src.physics_sanitizer.joint_scene_physics import align_and_couple_scene_trajectory


def _make_hand_at(x, y, z):
    return [[x + (j % 5) * 4.0, y + (j // 5) * 4.0, z] for j in range(21)]


def test_joint_alignment_fixes_15cm_z_desync_and_enforces_one_obj_per_hand():
    n = 30
    frames = []
    obj0_tr = []
    obj1_tr = []
    obj2_tr = []
    for i in range(n):
        frames.append({
            "t": round(i / 30.0, 4),
            "workpiece_pos": [0.0, -30.0, 500.0],
            "workpiece_quat": [0.0, 0.0, 0.0, 1.0],
            "rh_joints": _make_hand_at(85.0, -30.0, 500.0),  # detached ~55mm from 57mm padlock
            "lh_joints": _make_hand_at(-95.0, -30.0, 500.0),
        })
        # Opsis frame shifted by -154mm in Z
        obj0_tr.append({"visible": True, "pos": [0.0, -30.0, 346.0], "quat": [0, 0, 0, 1]})
        obj1_tr.append({"visible": True, "pos": [40.0, -35.0, 346.0], "quat": [0, 0, 0, 1]})
        obj2_tr.append({"visible": True, "pos": [-40.0, -25.0, 310.0], "quat": [0, 0, 0, 1]})

    traj = {
        "clip_id": "test_padlock_keys",
        "fps": 30.0,
        "workpiece_name": "American Lock 1100 Padlock",
        "workpiece_dims_mm": {"width": 57.0, "depth": 25.0, "height": 58.0},
        "frames": frames,
        "scene_objects": [
            {"object_id": "obj_0", "name": "Padlock", "held_by": "RH", "dims_mm": [57, 25, 58], "trajectory_6dof": obj0_tr},
            {"object_id": "obj_1", "name": "Keys", "held_by": "LH", "dims_mm": [45, 10, 20], "trajectory_6dof": obj1_tr},
            {"object_id": "obj_2", "name": "Cylinder", "held_by": "LH", "dims_mm": [22, 27, 45], "trajectory_6dof": obj2_tr},
        ],
    }

    audit = align_and_couple_scene_trajectory(traj)
    assert abs(audit["opsis_to_praxis_shift_mm"][2] - 154.0) < 1.0
    assert audit["hand_coupled_frame_instances"] > 0

    # Keys (obj_1) must now be in the ~500mm Z plane, NOT 346mm!
    key_z = traj["scene_objects"][1]["trajectory_6dof"][10]["pos"][2]
    assert abs(key_z - 500.0) < 25.0

    # Strict <= 1 secondary object held per hand: obj_2 demoted to TABLETOP
    assert traj["scene_objects"][2]["held_by"] == "TABLETOP"

    # Per-frame physics state populated (stationary on support with hands nearby -> TOUCHED_ON_SUPPORT or HELD)
    assert frames[10]["wp_physics_state"] in ("HELD_BIMANUAL", "HELD_RH", "HELD_LH", "TOUCHED_ON_SUPPORT")


def test_rolling_on_support_vs_floating_in_air_warnings():
    # 20 frames resting on table (Y = 0), 10 frames rolling smoothly along X on table (Y = 0),
    # 10 frames floating unheld high in the air (Y = 180)
    frames = []
    zeros = [[0.0, 0.0, 0.0]] * 21
    for i in range(40):
        if i < 20:
            pos = [0.0, 0.0, 500.0]
        elif i < 30:
            pos = [(i - 20) * 5.0, 0.0, 500.0]  # 150 mm/s rolling along X on support plane
        else:
            pos = [50.0, 180.0, 500.0]  # floating 180mm above support with no hands!
        frames.append({
            "t": round(i / 30.0, 4),
            "workpiece_pos": pos,
            "workpiece_quat": [0, 0, 0, 1],
            "rh_joints": zeros,
            "lh_joints": zeros,
        })

    traj = {
        "clip_id": "test_rolling_vs_floating",
        "fps": 30.0,
        "workpiece_name": "Drop Key Cylinder",
        "workpiece_dims_mm": {"width": 40.0, "depth": 40.0, "height": 40.0},
        "frames": frames,
        "scene_objects": [],
    }
    align_and_couple_scene_trajectory(traj)

    assert frames[5]["wp_physics_state"] == "RESTING_ON_SUPPORT"
    assert frames[25]["wp_physics_state"] == "ROLLING_ON_SUPPORT"
    assert frames[35]["wp_physics_state"] == "UNHELD_IN_AIR"

    warn_map = {w["code"]: w for w in traj["physics_warnings"]}
    assert "ROLLING_ON_SUPPORT" in warn_map and warn_map["ROLLING_ON_SUPPORT"]["severity"] == "info"
    assert "FLOATING_UNHELD_OBJECT" in warn_map and warn_map["FLOATING_UNHELD_OBJECT"]["severity"] == "warning"


def test_zero_object_object_and_hand_object_penetration_and_no_teleport():
    from src.physics_sanitizer.sdf import sdf_box

    # Reproduce Victorinox bug: knife buried inside box + hand penetrating 30mm inside box
    # Reproduce Padlock bug: keys on opposite side of padlock + pointing hand appears
    frames = []
    obj0_tr, obj1_tr = [], []
    # Pointing hand: index tip extended 120mm from wrist, middle/ring/pinky curled at 50mm
    pointing_lh = [[0.0, 0.0, 500.0] for _ in range(21)]
    pointing_lh[0] = [-160.0, 0.0, 500.0]
    pointing_lh[8] = [-40.0, 0.0, 500.0]   # index tip extended 120mm
    pointing_lh[12] = [-110.0, 0.0, 500.0] # middle curled (50mm)
    pointing_lh[16] = [-115.0, 0.0, 500.0] # ring curled (45mm)
    pointing_lh[20] = [-120.0, 0.0, 500.0] # pinky curled (40mm)

    for i in range(20):
        # Hand placed right inside the 200x100x70 box on every frame
        rh_inside = [[10.0 + (j % 4) * 3.0, 5.0 + (j // 4) * 3.0, 500.0] for j in range(21)]
        frames.append({
            "t": round(i / 30.0, 4),
            "workpiece_pos": [0.0, 0.0, 500.0],
            "workpiece_quat": [0, 0, 0, 1],
            "rh_joints": rh_inside,
            "lh_joints": pointing_lh if i >= 10 else [[0.0, 0.0, 0.0]] * 21,
        })
        obj0_tr.append({"visible": True, "pos": [0.0, 0.0, 500.0], "quat": [0, 0, 0, 1]})
        # Knife buried inside box on frames 0..19
        obj1_tr.append({"visible": True, "pos": [50.0, 10.0, 500.0], "quat": [0, 0, 0, 1]})

    traj = {
        "clip_id": "test_no_pen_no_teleport",
        "fps": 30.0,
        "workpiece_name": "Solid Steel Block",
        "workpiece_dims_mm": {"width": 200.0, "depth": 100.0, "height": 70.0},
        "frames": frames,
        "scene_objects": [
            {"object_id": "obj_0", "name": "Solid Steel Block", "role": "workpiece", "held_by": "RH", "dims_mm": [200, 100, 70], "trajectory_6dof": obj0_tr},
            {"object_id": "obj_1", "name": "Knife", "role": "tool", "held_by": "LH", "dims_mm": [90, 30, 20], "trajectory_6dof": obj1_tr},
        ],
    }

    audit = align_and_couple_scene_trajectory(traj)
    assert audit["obj_obj_penetrations_resolved"] == 20
    assert audit["hand_penetrations_resolved"] >= 20

    # Verify ZERO hand-box penetration after fix (Three.js Y-up: [X=W, Y=H, Z=D])
    box_half = np.array([100.0, 35.0, 50.0])
    knife_half = np.array([45.0, 10.0, 15.0])
    for i, fr in enumerate(frames):
        rh = np.asarray(fr["rh_joints"], dtype=float)
        assert float(np.min(sdf_box(rh - np.array([0.0, 0.0, 500.0]), box_half))) >= 0.0
        k_pos = np.asarray(traj["scene_objects"][1]["trajectory_6dof"][i]["pos"], dtype=float)
        # Verify ZERO knife-box overlap
        overlap = (box_half + knife_half) - np.abs(k_pos - np.array([0.0, 0.0, 500.0]))
        assert not np.all(overlap > 0.0), f"Knife still penetrates box on frame {i}: pos={k_pos}"
        # Pointing LH must NOT mark knife as HELD_LH when LH appears on frame 10+
        if i >= 10:
            assert traj["scene_objects"][1]["trajectory_6dof"][i]["physics_state"] != "HELD_LH"


def test_hollow_container_nesting_allowed_and_ground_floor_always_defined():
    zeros = [[0.0, 0.0, 0.0]] * 21
    frames = []
    obj0_tr, obj1_tr = [], []
    # Moving in mid-air (no tabletop) — ground_floor_fallback must still be defined
    for i in range(15):
        y_pos = 100.0 + i * 15.0
        frames.append({
            "t": round(i / 30.0, 4),
            "workpiece_pos": [0.0, y_pos, 500.0],
            "workpiece_quat": [0, 0, 0, 1],
            "rh_joints": zeros,
            "lh_joints": zeros,
        })
        obj0_tr.append({"visible": True, "pos": [0.0, y_pos, 500.0], "quat": [0, 0, 0, 1]})
        # Smaller ID card nested inside open GAN box
        obj1_tr.append({"visible": True, "pos": [5.0, y_pos, 500.0], "quat": [0, 0, 0, 1]})

    traj = {
        "clip_id": "test_container_nesting",
        "fps": 30.0,
        "workpiece_name": "GAN 11 M Pro box",
        "workpiece_dims_mm": {"width": 130.0, "depth": 105.0, "height": 95.0},
        "frames": frames,
        "scene_objects": [
            {"object_id": "obj_0", "name": "GAN 11 M Pro box", "role": "container", "held_by": "RH", "dims_mm": [130, 105, 95], "trajectory_6dof": obj0_tr},
            {"object_id": "obj_1", "name": "GAN ID card", "role": "workpiece", "held_by": "LH", "dims_mm": [55, 2, 85], "trajectory_6dof": obj1_tr},
        ],
    }

    audit = align_and_couple_scene_trajectory(traj)
    # Nesting inside hollow box must NOT be pushed outside
    assert audit["obj_obj_penetrations_resolved"] == 0
    assert traj["scene_objects"][1]["trajectory_6dof"][5]["physics_state"] == "NESTED_IN_CONTAINER"
    # Ground floor must always be defined even when no tabletop is detected
    assert traj["support_plane_mm"]["type"] == "ground_floor_fallback"
    assert traj["support_plane_mm"]["ground_floor_y_mm"] < 0.0


def test_projective_2d_to_3d_places_objects_matching_video_layout():
    # Box at upper-center (v=0.30), Knife below it in video (v=0.55) -> Knife must be at Y < Y_box in Three.js Y-up!
    frames = [{
        "t": round(i / 30.0, 4),
        "workpiece_pos": [0.0, 0.0, 500.0],
        "workpiece_quat": [0, 0, 0, 1],
        "rh_joints": [[0.0, 0.0, 0.0]] * 21,
        "lh_joints": [[0.0, 0.0, 0.0]] * 21,
    } for i in range(10)]
    obj0_tr = [{"visible": True, "pos": [0.0, 0.0, 500.0], "bbox_2d": [0.35, 0.15, 0.65, 0.45]} for _ in range(10)]
    obj1_tr = [{"visible": True, "pos": [0.0, 999.0, 100.0], "bbox_2d": [0.45, 0.48, 0.70, 0.62]} for _ in range(10)]

    traj = {
        "clip_id": "test_proj_2d_3d",
        "fps": 30.0,
        "camera_intrinsics": {"fx": 1108.51, "fy": 1108.51, "cx": 640.0, "cy": 360.0},
        "workpiece_name": "Presentation Box",
        "workpiece_dims_mm": {"width": 200.0, "depth": 100.0, "height": 60.0},
        "frames": frames,
        "scene_objects": [
            {"object_id": "obj_0", "name": "Presentation Box", "role": "container", "held_by": "RH", "dims_mm": [200, 100, 60], "trajectory_6dof": obj0_tr},
            {"object_id": "obj_1", "name": "Pocket Knife", "role": "tool", "held_by": "TABLETOP", "dims_mm": [90, 25, 18], "trajectory_6dof": obj1_tr},
        ],
    }
    audit = align_and_couple_scene_trajectory(traj)
    assert audit["projective_2d_to_3d_instances"] == 10
    k_pos = traj["scene_objects"][1]["trajectory_6dof"][5]["pos"]
    # Knife is to the right (u=0.575 > 0.50) and BELOW (v=0.55 > 0.30 -> Y < 0)
    assert k_pos[0] > 10.0
    assert k_pos[1] < -20.0
    # 8-corner projected 3D parallelepiped populated for BOTH primary & secondary objects
    assert len(traj["frames"][5]["wp_bbox_2d"]) == 8
    assert len(traj["scene_objects"][1]["trajectory_6dof"][5]["bbox_3d_2d"]) == 8


def test_open_hand_cannot_hold_unimanual_but_two_open_hands_can_hold_bimanual():
    def _make_open_hand(wx, wy, wz, sign_x=1.0):
        pts = [[wx, wy, wz] for _ in range(21)]
        pts[4] = [wx - sign_x * 65.0, wy - 55.0, wz]   # thumb spread wide
        pts[8] = [wx - sign_x * 115.0, wy + 25.0, wz]  # index extended (gap > 85mm)
        pts[9] = [wx - sign_x * 60.0, wy, wz]
        pts[12] = [wx - sign_x * 125.0, wy + 10.0, wz] # middle extended
        pts[16] = [wx - sign_x * 115.0, wy - 5.0, wz]  # ring extended
        pts[20] = [wx - sign_x * 95.0, wy - 15.0, wz]
        return pts

    zeros = [[0.0, 0.0, 0.0]] * 21
    frames = []
    # Object moving upward in mid-air (no tabletop)
    # Frames 0..4: ONLY ONE open right hand nearby -> MUST NOT be HELD_RH (stays UNHELD_IN_AIR)
    # Frames 5..9: BOTH open hands flanking -> MUST be HELD_BIMANUAL!
    for i in range(10):
        y = 100.0 + i * 25.0
        rh = _make_open_hand(155.0, y, 500.0, sign_x=1.0)
        lh = _make_open_hand(-155.0, y, 500.0, sign_x=-1.0) if i >= 5 else zeros
        frames.append({
            "t": round(i / 30.0, 4),
            "workpiece_pos": [0.0, y, 500.0],
            "workpiece_quat": [0, 0, 0, 1],
            "rh_joints": rh,
            "lh_joints": lh,
        })

    traj = {
        "clip_id": "test_open_hand_rule",
        "fps": 30.0,
        "workpiece_name": "Box",
        "workpiece_dims_mm": {"width": 120.0, "depth": 80.0, "height": 60.0},
        "frames": frames,
        "scene_objects": [],
    }
    align_and_couple_scene_trajectory(traj)
    assert frames[2]["wp_physics_state"] == "UNHELD_IN_AIR"
    assert frames[7]["wp_physics_state"] == "HELD_BIMANUAL"


def test_visual_render_and_compare_corrects_90deg_rotated_obj(tmp_path):
    import cv2
    import trimesh
    from src.pose_extraction.visual_6dof_orienter import solve_initial_object_orientation_render_compare

    # Create a tall vertical box (40 x 160 x 40 mm) while the video ROI is WIDE horizontal (160 x 40 px)
    mesh = trimesh.creation.box(extents=[40.0, 160.0, 40.0])
    obj_p = str(tmp_path / "tall_box.obj")
    mesh.export(obj_p)

    # Synthetic video frame with a bright horizontal rectangle inside bbox [0.2, 0.4, 0.8, 0.55]
    img = np.full((240, 320, 3), 25, dtype=np.uint8)
    cv2.rectangle(img, (64, 96), (256, 132), (220, 210, 200), -1)

    q, diag = solve_initial_object_orientation_render_compare(obj_p, img, [0.2, 0.4, 0.8, 0.55])
    assert diag["solved"] is True
    assert len(q) == 4
    # Must rotate away from identity so the long 160mm axis aligns horizontally with the wide video ROI!
    assert not np.allclose(q, [0.0, 0.0, 0.0, 1.0], atol=1e-2)


def test_dense_optical_flow_tracks_moving_object_between_keyframes(tmp_path):
    import cv2
    from src.pose_extraction.dense_object_tracker_2d import track_dense_bboxes_optical_flow

    mp4_p = str(tmp_path / "moving_box.mp4")
    vw = cv2.VideoWriter(mp4_p, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    rng = np.random.default_rng(7)
    patch = rng.integers(80, 240, size=(60, 60, 3), dtype=np.uint8)
    for f in range(16):
        frame = np.full((240, 320, 3), 20, dtype=np.uint8)
        cx = int(60 + f * 6)  # moves +6 px/frame to the right
        frame[90:150, cx:cx + 60] = patch
        vw.write(frame)
    vw.release()

    # Sparse keyframes only at f=0 and f=15 (linearly interpolated in between)
    tr = []
    for f in range(16):
        x1 = (60 + f * 6) / 320.0
        tr.append({"visible": True, "bbox_2d": [x1, 90 / 240.0, (60 + f * 6 + 60) / 320.0, 150 / 240.0]})
    scene_objs = [{"object_id": "obj_0", "trajectory_6dof": tr}]
    res = track_dense_bboxes_optical_flow(mp4_p, scene_objs, max_flow_stride=1)
    assert res["tracked_objects"] == 1
    assert res["refined_frames"] >= 10


def test_tilted_3d_support_plane_fit():
    from src.physics_sanitizer.joint_scene_physics import _fit_tilted_support_plane

    # Points on a plane tilted by ~10 deg along Z: y = 0.176 * z - 50
    pts = [(float(x), 0.176 * float(z) - 50.0, float(z)) for x in (-80, 0, 80) for z in (420, 500, 580)]
    a, b, c, tilt = _fit_tilted_support_plane(pts, fallback_y_mm=-50.0)
    assert abs(a) < 1e-3
    assert abs(b - 0.176) < 1e-3
    assert 9.5 <= tilt <= 10.5

