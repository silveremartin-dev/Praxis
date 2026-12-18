"""
Cross-Repository Integration & API Contract Tests: Opsis <-> Praxis.

Guards against breaking changes between `Opsis` (3D object discovery & reconstruction)
and `Praxis` (bimanual hand manipulation, physics sanitization, MuJoCo 3.x & LeRobot):
1. All 10 delegated Praxis modules resolve cleanly to `opsis`.
2. Zero-friction "Opsis produces, Praxis consumes" pack & zip round-trip.
3. Opsis CoACD multi-hull collision OBJ -> Praxis MuJoCo 3.x multi-geom replay.
4. Opsis EasyHOI/HOLD contact refiner callable from Praxis.
5. Official robot URDF STL visual meshes bundled & registered in Praxis Studio.
6. Multi-dataset MoCap adapters (DexYCB, HO3D-v3, OakInk, ARCTIC).
"""

import importlib
import json
import os
import zipfile

import numpy as np
import trimesh

from opsis.hoi_contact_refiner import refine_hoi_contact_poses
from opsis.praxis_bridge import export_praxis_object_pack, load_opsis_object_pack
from src.feasibility.mujoco_verifier import MuJoCoVerifier
from src.ingestion.mocap_dataset_adapters import (
    MOCAP_DATASET_REGISTRY,
    normalize_arctic_sample,
    normalize_ho3d_sample,
    normalize_oakink_sample,
)
from src.studio.robot_specs import get_robot_spec, list_robot_specs

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def test_all_10_delegated_opsis_modules_import_cleanly():
    delegated = [
        ("src.dynamics.florence2_detector", "Florence2ObjectDetector"),
        ("src.dynamics.scene_object_registry", "DynamicSceneObjectRegistry"),
        ("src.dynamics.visual_object_identifier", "VisualObjectIdentifier"),
        ("src.dynamics.web_physical_grounding", "PhysicalSpecResolver"),
        ("src.pose_extraction.grounded_sam2_detector", "estimate_metric_intrinsics_depth_pro"),
        ("src.pose_extraction.object_3d_plugins", "reconstruct_object_3d_with_plugins"),
        ("src.pose_extraction.object_6dof_tracker", "solve_object_6dof_with_plugins"),
        ("src.pose_extraction.object_mesh_3d_gen", "export_coacd_collision_parts"),
        ("src.pose_extraction.object_solver", "discover_scene_object_tracks"),
        ("src.pose_extraction.sam2_object_reconstructor", "track_and_reconstruct_object_sam2"),
    ]
    for mod_name, attr in delegated:
        mod = importlib.import_module(mod_name)
        assert hasattr(mod, attr), f"{mod_name} missing expected delegated symbol {attr}"


def test_opsis_produces_praxis_consumes_pack_and_zip(tmp_path):
    # Simulate an Opsis output tree
    opsis_root = tmp_path / "opsis_repo"
    (opsis_root / "data" / "processed").mkdir(parents=True)
    (opsis_root / "data" / "models").mkdir(parents=True)

    cid = "yt_contract_test_shot1"
    traj = {
        "clip_id": cid,
        "engine": "Opsis",
        "workpiece_name": "Master Lock No. 3",
        "workpiece_dims_mm": {"width": 40.0, "depth": 22.0, "height": 50.0},
        "workpiece_physics": {"estimated_mass_g": 195.0},
        "physical_spec": {"name": "Master Lock No. 3", "mass_g": 195.0, "dims_mm": [40.0, 22.0, 50.0]},
        "scene_objects": [{"object_id": "obj_0", "name": "Master Lock No. 3", "dims_mm": [40.0, 22.0, 50.0]}],
        "obj_url": f"/data/models/{cid}_workpiece.obj",
    }
    (opsis_root / "data" / "processed" / f"{cid}_trajectory.json").write_text(json.dumps(traj), encoding="utf-8")

    box = trimesh.creation.box(extents=[40.0, 22.0, 50.0])
    box.export(str(opsis_root / "data" / "models" / f"{cid}_workpiece.obj"))
    box.export(str(opsis_root / "data" / "models" / f"{cid}_workpiece_collision.obj"))

    # 1. Export per-clip pack & consume in Praxis
    packs_dir = tmp_path / "packs"
    pack_path = export_praxis_object_pack(cid, str(opsis_root), str(packs_dir))
    assert pack_path is not None and os.path.isdir(pack_path)

    praxis_models = tmp_path / "praxis_models"
    loaded = load_opsis_object_pack(cid, str(packs_dir), str(praxis_models))
    assert loaded is not None
    assert loaded["workpiece_name"] == "Master Lock No. 3"
    assert loaded["workpiece_dims_mm"] == [40.0, 22.0, 50.0]
    assert loaded["workpiece_mass_g"] == 195.0
    assert loaded["collision_obj_path"] is not None
    assert os.path.isfile(loaded["collision_obj_path"])

    # 2. Bundle zip consumption ("MyDrive/Opsis_Outputs/opsis_studio_bundle.zip")
    zip_dir = tmp_path / "drive_out"
    zip_dir.mkdir()
    zip_path = zip_dir / "opsis_studio_bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(opsis_root / "data" / "processed" / f"{cid}_trajectory.json", f"data/processed/{cid}_trajectory.json")
        zf.write(opsis_root / "data" / "models" / f"{cid}_workpiece.obj", f"data/models/{cid}_workpiece.obj")
        zf.write(opsis_root / "data" / "models" / f"{cid}_workpiece_collision.obj", f"data/models/{cid}_workpiece_collision.obj")

    praxis_models_zip = tmp_path / "praxis_models_zip"
    loaded_zip = load_opsis_object_pack(cid, str(zip_dir), str(praxis_models_zip))
    assert loaded_zip is not None
    assert loaded_zip["source"].startswith("opsis_zip:")
    assert os.path.isfile(praxis_models_zip / f"{cid}_workpiece_collision.obj")


def test_coacd_multi_hull_collision_in_mujoco_replay(tmp_path):
    # Create a 2-part disconnected convex-hull collision OBJ (e.g. padlock body + shackle) in mm
    body_hull = trimesh.creation.box(extents=[40.0, 22.0, 35.0])
    shackle_hull = trimesh.creation.box(extents=[24.0, 10.0, 20.0])
    shackle_hull.apply_translation([0.0, 0.0, 32.0])
    combined = trimesh.util.concatenate([body_hull, shackle_hull])
    col_path = str(tmp_path / "padlock_coacd_collision.obj")
    combined.export(col_path)

    # Minimal 20-frame lifted trajectory (well above tabletop)
    frames = []
    for k in range(20):
        rh = [[25.0 + j * 1.0, 80.0 + k * 0.5, 0.0] for j in range(21)]
        frames.append({
            "t": round(k / 30.0, 4),
            "workpiece_pos": [0.0, 80.0 + k * 0.5, 0.0],
            "workpiece_quat": [0.0, 0.0, 0.0, 1.0],
            "held_by": "RH",
            "rh_joints": rh,
            "lh_joints": [[0.0, 0.0, 0.0]] * 21,
        })
    traj = {
        "clip_id": "test_coacd_padlock",
        "fps": 30.0,
        "workpiece_dims_mm": {"width": 40.0, "depth": 22.0, "height": 65.0},
        "physical_spec": {"mass_g": 195.0, "friction_coeff": 0.5},
        "collision_obj_path": col_path,
        "frames": frames,
    }

    res = MuJoCoVerifier().simulate_full_scene_trajectory(
        scene_id="test_coacd_padlock",
        traj_data=traj,
        robot_id="unitree_h1",
        impulse_n=0.5,
    )
    assert res["collision_geometry_mode"] == "coacd_convex_hulls"
    assert res["num_collision_hulls"] == 2
    assert res["is_dynamically_stable"] is True
    assert res["grasp_survived"] is True


def test_easyhoi_contact_refiner_reduces_penetration():
    # Fingertip penetrating 10mm into a 60x60x60mm object
    wp = [[0.0, 0.0, 0.0] for _ in range(10)]
    quats = [[0.0, 0.0, 0.0, 1.0] for _ in range(10)]
    rh = []
    for _ in range(10):
        pts = [[60.0, 0.0, 0.0] for _ in range(21)]
        pts[4] = [20.0, 0.0, 0.0]  # thumb tip 10mm inside +X face (half-extent=30mm)
        pts[8] = [20.0, 5.0, 0.0]  # index tip 10mm inside +X face
        rh.append(pts)
    lh = [[[0.0, 0.0, 0.0]] * 21 for _ in range(10)]

    refined_wp, refined_q, audit = refine_hoi_contact_poses(
        wp, quats, [60.0, 60.0, 60.0], rh_3d=rh, lh_3d=lh
    )
    assert len(refined_wp) == 10 and len(refined_q) == 10
    assert audit["mean_penetration_after_mm"] < audit["mean_penetration_before_mm"]


def test_official_robot_stl_meshes_bundled_and_registered():
    specs = {s["id"]: s for s in list_robot_specs()}
    for rid in ("unitree_h1", "aloha_viperx", "franka_panda"):
        assert rid in specs
        mesh_files = specs[rid]["mesh_files"]
        assert len(mesh_files) >= 2
        for part, url in mesh_files.items():
            rel = url.lstrip("/").replace("/", os.sep)
            abs_p = os.path.join(REPO_ROOT, rel)
            assert os.path.isfile(abs_p), f"Missing official STL for {rid}.{part}: {abs_p}"
            assert os.path.getsize(abs_p) > 1000


def test_multidataset_mocap_adapters_normalize_all_4_benchmarks():
    assert set(MOCAP_DATASET_REGISTRY.keys()) == {"dexycb", "ho3d_v3", "oakink", "arctic"}

    K = np.array([[615.0, 0.0, 320.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]])
    # HO3D-v3 uses OpenGL meters (-Z forward) -> should become +Z forward in mm
    ho3d_j = np.zeros((21, 3), dtype=np.float64)
    ho3d_j[:, 2] = -0.55
    s_ho3d = normalize_ho3d_sample({"handJoints3D": ho3d_j, "camMat": K, "objName": "003_cracker_box"}, "seq1", 0)
    assert s_ho3d is not None and np.allclose(s_ho3d.rh_joints_3d_mm[:, 2], 550.0)

    # OakInk meters -> mm
    oak_j = np.zeros((21, 3), dtype=np.float64)
    oak_j[:, 2] = 0.60
    s_oak = normalize_oakink_sample({"hand_j": oak_j, "cam_intr": K, "obj_name": "mug"}, "seq2", 0)
    assert s_oak is not None and np.allclose(s_oak.rh_joints_3d_mm[:, 2], 600.0)

    # ARCTIC bimanual LH + RH + articulation angle
    s_arc = normalize_arctic_sample(
        {"joints_3d_r": oak_j, "joints_3d_l": oak_j, "K_ego": K, "obj_name": "laptop", "obj_arti": 1.25},
        "seq3",
        0,
    )
    assert s_arc is not None
    assert s_arc.rh_joints_3d_mm is not None and s_arc.lh_joints_3d_mm is not None
    assert s_arc.articulation_angle_rad == 1.25
