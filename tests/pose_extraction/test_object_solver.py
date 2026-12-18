"""Unit tests for the Dedicated 3D Object Solver (`src/pose_extraction/object_solver.py`) and hand-cache reuse."""

import json
import os
import cv2
import numpy as np

from src.pose_extraction.object_solver import (
    ObjectObservation,
    ObjectTrack,
    apply_lifecycle_gated_sdf,
    arbitrate_metric_object_dims,
    bake_multiview_texture_onto_obj,
    harvest_multiview_crops,
)
from scripts.run_youtube_e2e_pipeline import load_cached_hands


def test_harvest_multiview_crops_prefers_diverse_sharp_views():
    obs = []
    for i in range(10):
        crop = np.full((32, 32, 4), 200, dtype=np.uint8)
        obs.append(
            ObjectObservation(
                frame_idx=i * 30,
                time_sec=float(i),
                bbox_norm=(0.3, 0.3, 0.6, 0.6),
                area_norm=0.09,
                aspect_ratio=0.7 + (i % 4) * 0.3,
                sharpness=100.0 + i * 20.0,
                hand_overlap=0.1,
                near_hand="RH",
                score=1.0 + i * 0.1,
                crop_rgba=crop,
            )
        )
    views = harvest_multiview_crops(obs, max_views=4, min_time_gap_sec=0.8)
    assert len(views) == 4
    # Strictly sorted chronologically and unique frame indices
    frame_ids = [v.frame_idx for v in views]
    assert frame_ids == sorted(set(frame_ids))


def test_bake_multiview_texture_onto_obj_metric_scale_and_atlas(tmp_path):
    # Minimal unit cube OBJ
    cube_obj = tmp_path / "unit_cube.obj"
    cube_obj.write_text(
        "\n".join([
            "v -0.5 -0.5 -0.5", "v 0.5 -0.5 -0.5", "v 0.5 0.5 -0.5", "v -0.5 0.5 -0.5",
            "v -0.5 -0.5 0.5", "v 0.5 -0.5 0.5", "v 0.5 0.5 0.5", "v -0.5 0.5 0.5",
            "f 1 2 3 4", "f 5 6 7 8", "f 1 2 6 5", "f 2 3 7 6", "f 3 4 8 7", "f 4 1 5 8",
        ]),
        encoding="utf-8",
    )
    crops = [
        np.full((48, 48, 4), [220, 40, 40, 255], dtype=np.uint8),
        np.full((48, 48, 4), [40, 220, 40, 255], dtype=np.uint8),
        np.full((48, 48, 4), [40, 40, 220, 255], dtype=np.uint8),
    ]
    out_obj = tmp_path / "baked_cube.obj"
    info = bake_multiview_texture_onto_obj(
        obj_path=str(cube_obj),
        crops_rgba=crops,
        target_dims_mm=[44.0, 20.0, 50.0],
        out_obj_path=str(out_obj),
        tile_size=64,
    )
    assert os.path.isfile(info["obj_path"])
    assert os.path.isfile(info["mtl_path"])
    assert os.path.isfile(info["png_path"])
    assert info["num_views_baked"] == 3
    assert info["metric_dims_mm"] == [44.0, 20.0, 50.0]

    atlas = cv2.imread(info["png_path"])
    assert atlas is not None
    assert atlas.shape == (128, 192, 3)


def test_apply_lifecycle_gated_sdf_no_phantom_repulsion():
    # 6 frames: Object A is active only in frames 0..2 at origin; Object B enters in frames 4..5 at X=100
    # Finger stays at [0, 0, 0] across all frames:
    # - Must be pushed out on frames 0..2 (Object A active)
    # - Must NOT be pushed on frames 3..5 (Object A has left -> zero phantom repulsion!)
    rh = [[[0.0, 0.0, 0.0] for _ in range(21)] for _ in range(6)]
    for t in range(6):
        rh[t][8] = [1.0, 0.0, 0.0]  # Index fingertip inside Object A's box
    lh = [[[0.0, 0.0, 0.0] for _ in range(21)] for _ in range(6)]

    objects = [
        {
            "frame_appear": 0,
            "frame_disappear": 2,
            "half_extents_mm": [20.0, 20.0, 20.0],
            "positions": [[0.0, 0.0, 0.0]] * 6,
        },
        {
            "frame_appear": 4,
            "frame_disappear": 5,
            "half_extents_mm": [15.0, 15.0, 15.0],
            "positions": [[100.0, 0.0, 0.0]] * 6,
        },
    ]
    rh_out, _, audit = apply_lifecycle_gated_sdf(rh, lh, objects, clearance_mm=0.5)
    assert audit["lifecycle_gated"] is True
    assert audit["max_penetration_after_mm"] == 0.0
    # Active frames 0..2: finger pushed outside 20.5 mm box
    assert abs(rh_out[0][8][0]) > 20.0 or abs(rh_out[0][8][1]) > 20.0 or abs(rh_out[0][8][2]) > 20.0
    # Inactive frames 3..5: Object A is gone -> finger remains untouched at [1.0, 0.0, 0.0]!
    assert rh_out[3][8] == [1.0, 0.0, 0.0]
    assert rh_out[5][8] == [1.0, 0.0, 0.0]


def test_load_cached_hands_from_cache_dir(tmp_path):
    cid = "yt_test_cache_shot1"
    cdir = tmp_path / cid
    cdir.mkdir()
    joints = [[10.0 + i, 5.0, 480.0] for i in range(21)]
    traj = {
        "clip_id": cid,
        "frames": [
            {"t": 0.0, "rh_joints": joints, "lh_joints": [[0.0, 0.0, 0.0]] * 21, "rh_2d": [[0.5, 0.5]] * 21, "lh_2d": [[-1.0, -1.0]] * 21},
            {"t": 0.033, "rh_joints": joints, "lh_joints": [[0.0, 0.0, 0.0]] * 21, "rh_2d": [[0.5, 0.5]] * 21, "lh_2d": [[-1.0, -1.0]] * 21},
        ],
        "mano_faces": [[0, 1, 2]],
        "mano_rh_keyframes": {"0": [[0.0, 0.0, 0.0]] * 778},
    }
    (cdir / f"{cid}_trajectory.json").write_text(json.dumps(traj), encoding="utf-8")

    loaded = load_cached_hands(cid, cache_dir=str(tmp_path))
    assert loaded is not None
    assert loaded["n_frames"] == 2
    assert loaded["tracked_frames"] == 2
    assert loaded["lh_tracked_frames"] == 0
    assert loaded["mano_faces"] == [[0, 1, 2]]


def test_arbitrate_metric_object_dims_hand_ruler_override():
    # Object spans 320 px on a 1280px image with fx=960 at hand depth Z=600mm -> true width = 200mm
    obs = [
        ObjectObservation(
            frame_idx=i,
            time_sec=float(i) / 30.0,
            bbox_norm=(0.375, 0.35, 0.625, 0.55),  # 320px wide, 144px tall on 1280x720
            area_norm=0.05,
            aspect_ratio=2.22,
            sharpness=200.0,
            hand_overlap=0.1,
            near_hand="BIMANUAL",
            score=1.0,
        )
        for i in range(4)
    ]
    tr = ObjectTrack(
        track_id="obj_0",
        label="box",
        is_manipulated=True,
        held_by="BIMANUAL",
        frame_appear=0,
        frame_disappear=3,
        t_appear_sec=0.0,
        t_disappear_sec=0.1,
        motion_energy=0.05,
        observations=obs,
    )
    rh_3d = [[[0.0, 0.0, 600.0] for _ in range(21)] for _ in range(4)]

    # Case 1: Wrong catalog prior (91x26x18mm knife) vs 200mm visual box -> hand ruler overrides!
    dims_over, info_over = arbitrate_metric_object_dims(tr, rh_3d, None, fx=960.0, fy=960.0, img_w=1280, img_h=720, vlm_or_catalog_dims_mm=[91.0, 26.0, 18.0])
    assert info_over["source"] == "hand_ruler_override"
    assert 190.0 <= dims_over[0] <= 210.0

    # Case 2: Accurate prior (200x80x95mm box) agrees within 1.45x -> keep exact prior!
    dims_keep, info_keep = arbitrate_metric_object_dims(tr, rh_3d, None, fx=960.0, fy=960.0, img_w=1280, img_h=720, vlm_or_catalog_dims_mm=[200.0, 80.0, 95.0])
    assert info_keep["source"] == "prior_verified_by_hand_ruler"
    assert dims_keep == [200.0, 80.0, 95.0]

