"""
Unit tests for 2-Level 3D Object Plugins (`src/pose_extraction/object_3d_plugins.py`)
and Rigid 6-DoF Object Tracker (`src/pose_extraction/object_6dof_tracker.py`).
"""

import os
import tempfile

import cv2
import numpy as np

from src.pose_extraction.object_3d_plugins import (
    LEVEL2_GENERATIVE_PLUGINS,
    reconstruct_object_3d_with_plugins,
)
from src.pose_extraction.object_6dof_tracker import solve_object_6dof_with_plugins


def test_three_generative_3d_plugins_registered():
    assert set(LEVEL2_GENERATIVE_PLUGINS.keys()) == {"hunyuan3d", "trellis", "triposg"}


def test_plugin_all_mode_exports_side_by_side_variants(monkeypatch):
    import trimesh
    from src.pose_extraction import object_3d_plugins as mod

    def _fake_gen(bgr_frame, obj_mask, target_dims_mm, out_obj_path):
        trimesh.creation.box(extents=target_dims_mm).export(out_obj_path)
        return out_obj_path

    monkeypatch.setitem(mod.LEVEL2_GENERATIVE_PLUGINS, "hunyuan3d", _fake_gen)
    monkeypatch.setitem(mod.LEVEL2_GENERATIVE_PLUGINS, "trellis", _fake_gen)
    monkeypatch.setitem(mod.LEVEL2_GENERATIVE_PLUGINS, "triposg", _fake_gen)

    with tempfile.TemporaryDirectory() as tmpdir:
        out_obj = os.path.join(tmpdir, "test_obj_workpiece.obj")
        bgr = np.full((128, 128, 3), 120, dtype=np.uint8)
        mask = np.zeros((128, 128), dtype=np.uint8)
        mask[24:104, 32:96] = 255
        res_path, backend = reconstruct_object_3d_with_plugins(
            bgr, mask, [96.0, 58.0, 191.0], out_obj, object_name="Unseen Object", plugin_mode="all"
        )
        assert res_path is not None
        assert "level2_hunyuan3d" in backend and "level2_trellis" in backend and "level2_triposg" in backend
        assert os.path.isfile(out_obj)
        assert os.path.isfile(os.path.join(tmpdir, "test_obj_workpiece_hunyuan3d.obj"))
        assert os.path.isfile(os.path.join(tmpdir, "test_obj_workpiece_trellis.obj"))
        assert os.path.isfile(os.path.join(tmpdir, "test_obj_workpiece_triposg.obj"))


def test_pnp_6dof_tracker_runs_on_synthetic_rotating_object():
    with tempfile.TemporaryDirectory() as tmpdir:
        vid_path = os.path.join(tmpdir, "rot_obj.mp4")
        w, h = 320, 240
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(vid_path, fourcc, 30.0, (w, h))

        # Draw textured checkerboard square translating gently across 12 frames
        rng = np.random.default_rng(42)
        patch = rng.integers(0, 255, size=(80, 80, 3), dtype=np.uint8)
        masks = []
        for i in range(12):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            x0 = 100 + i * 3
            y0 = 80
            frame[y0 : y0 + 80, x0 : x0 + 80] = patch
            writer.write(frame)
            m = np.zeros((h, w), dtype=np.uint8)
            m[y0 : y0 + 80, x0 : x0 + 80] = 1
            masks.append(m)
        writer.release()

        poses, backend = solve_object_6dof_with_plugins(
            vid_path, "", masks, fx=300.0, fy=300.0, cx=160.0, cy=120.0, z_ref_mm=600.0, plugin_mode="pnp_render_compare"
        )
        assert backend == "pnp_render_compare"
        assert len(poses) == 12
        # Verify object translated along +X
        assert poses[-1][0][0] > poses[0][0][0] + 20.0
