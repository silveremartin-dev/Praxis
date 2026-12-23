"""
Unit tests for `src/semantics/task_graph_extractor.py` and `src/semantics/skill_library.py`.
"""

import json
import os

from src.semantics.skill_library import build_skill_library_catalog, load_skill_library_catalog
from src.semantics.task_graph_extractor import (
    CANONICAL_SKILLS,
    _normalize_skill,
    extract_semantic_task_graph,
    segment_physics_events,
)


def _make_synthetic_trajectory(clip_id: str = "yt_test_clip_shot1_0s_6s", fps: float = 30.0) -> dict:
    """Creates a 180-frame (6s) trajectory with 3 distinct physical contact phases."""
    n = 180
    frames = []
    obj_t6 = []
    active_hand = [[10.0, 20.0, 30.0]] * 21
    zero_hand = [[0.0, 0.0, 0.0]] * 21

    for i in range(n):
        if i < 60:
            state = "RESTING_ON_SUPPORT"
            rh, lh = zero_hand, zero_hand
            pos = [0.0, 0.0, 0.0]
            rot = [0.0, 0.0, 0.0]
        elif i < 120:
            state = "HELD_BIMANUAL"
            rh, lh = active_hand, active_hand
            t = (i - 60) / 60.0
            pos = [0.0, 60.0 * t, 0.0]
            rot = [0.0, 45.0 * t, 0.0]
        else:
            state = "HELD_RH"
            rh, lh = active_hand, zero_hand
            t = (i - 120) / 60.0
            pos = [40.0 * t, 60.0, 0.0]
            rot = [0.0, 45.0, 0.0]

        frames.append({
            "frame_idx": i,
            "t_sec": round(i / fps, 4),
            "rh_joints": rh,
            "lh_joints": lh,
            "workpiece_pos": pos,
            "workpiece_rot_deg": rot,
            "physics_state": state,
        })
        obj_t6.append({
            "frame_idx": i,
            "pos": pos,
            "rot_deg": rot,
            "physics_state": state,
        })

    return {
        "clip_id": clip_id,
        "fps": fps,
        "workpiece_name": "Test Collector Box",
        "input_validation": {"passed": True, "status": "PASSED"},
        "yield_audit": {"status": "CERTIFIED", "filter_score": 0.95},
        "scene_objects": [
            {
                "name": "Test Collector Box",
                "role": "workpiece",
                "trajectory_6dof": obj_t6,
            }
        ],
        "frames": frames,
    }


def test_normalize_skill_maps_synonyms_into_canonical_taxonomy():
    assert _normalize_skill("slide_open") == "slide_open"
    assert _normalize_skill("Turn Key") == "turn_twist"
    assert _normalize_skill("loosen_screw") == "unscrew"
    assert _normalize_skill("pry with spudger") == "pry_open"
    assert _normalize_skill("unknown_xyz_action") == "manipulate_generic"
    for sk in CANONICAL_SKILLS:
        assert _normalize_skill(sk) == sk


def test_segment_physics_events_detects_three_contact_phases():
    traj = _make_synthetic_trajectory()
    steps = segment_physics_events(traj, min_segment_sec=0.5)
    assert len(steps) == 3
    assert steps[0]["frame_start"] == 0 and steps[0]["frame_end"] == 59
    assert steps[0]["hands"] == "NONE"
    assert steps[1]["frame_start"] == 60 and steps[1]["frame_end"] == 119
    assert steps[1]["hands"] == "BIMANUAL"
    assert steps[1]["skill"] in CANONICAL_SKILLS
    assert steps[2]["frame_start"] == 120 and steps[2]["frame_end"] == 179
    assert steps[2]["hands"] == "RH"
    assert steps[2]["skill"] in CANONICAL_SKILLS


def test_extract_semantic_task_graph_offline_and_build_skill_library(tmp_path):
    processed_dir = tmp_path / "processed"
    clips_dir = tmp_path / "clips"
    processed_dir.mkdir()
    clips_dir.mkdir()

    traj = _make_synthetic_trajectory("yt_demo_box_shot1_0s_6s")
    tg = extract_semantic_task_graph(traj, video_path="", use_gemini=False)
    assert tg["num_steps"] == 3
    assert tg["provider"] == "physics_state_machine"
    assert len(tg["skill_sequence"]) == 3
    assert all(sk in CANONICAL_SKILLS for sk in tg["skill_sequence"])
    assert tg["pre_condition"] and tg["post_condition"] and tg["vla_prompt"]

    traj["task_graph"] = tg
    traj_path = processed_dir / "yt_demo_box_shot1_0s_6s_trajectory.json"
    with open(traj_path, "w", encoding="utf-8") as f:
        json.dump(traj, f)

    out_catalog = str(tmp_path / "skill_library" / "catalog.json")
    catalog = build_skill_library_catalog(
        processed_dir=str(processed_dir),
        clips_dir=str(clips_dir),
        out_path=out_catalog,
    )
    assert os.path.isfile(out_catalog)
    assert catalog["total_clips"] == 1
    assert catalog["certified_clips"] == 1
    assert catalog["total_gesture_instances"] == 3
    assert catalog["unique_skills"] >= 2
    assert len(catalog["recipes"]) == 1
    assert catalog["recipes"][0]["clip_id"] == "yt_demo_box_shot1_0s_6s"

    reloaded = load_skill_library_catalog(out_catalog)
    assert reloaded["total_gesture_instances"] == 3
