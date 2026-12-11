"""
Two-Level 3D Object Reconstruction Plugin Registry (`src/pose_extraction/object_3d_plugins.py`).

Clean, explicit two-level architecture (no silent 2.5D box cheating):
- **Level 1 (`cad_catalog`)**: Verified existing 3D CAD mesh retrieval scaled to exact
  web-grounded metric dimensions `(width, depth, height)` in mm.
- **Level 2 (True 360-deg Generative Image-to-3D GPU Plugins)**:
  Selectable 3-way plugin architecture for benchmarking the top 2025-2026 models on the
  exact same Grounded-SAM-2 RGBA cutout:
    * `hunyuan3d` — Tencent Hunyuan3D-2mini (`hy3dgen`)
    * `trellis`   — Microsoft TRELLIS (`trellis`)
    * `triposg`   — VAST-AI TripoSG (`triposg`)
"""

import os
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import trimesh

from src.pose_extraction.object_mesh_3d_gen import (
    _save_clean_texture_png,
    _try_existing_cad_catalog,
    _try_hunyuan3d_gpu,
    _write_textured_obj,
)


def _rescale_and_export_3d_mesh(
    mesh: "trimesh.Trimesh",
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    target_dims_mm: List[float],
    out_obj_path: str,
) -> str:
    mesh.vertices -= mesh.bounding_box.centroid
    ext = np.maximum(mesh.extents, 1e-4)
    w_mm, d_mm, h_mm = float(target_dims_mm[0]), float(target_dims_mm[1]), float(target_dims_mm[2])
    mesh.vertices *= np.array([w_mm / ext[0], h_mm / ext[1], d_mm / ext[2]], dtype=np.float64)[None, :]

    png_path = os.path.splitext(out_obj_path)[0] + ".png"
    _save_clean_texture_png(bgr_frame, obj_mask, png_path)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    xmin, xmax = float(verts[:, 0].min()), float(verts[:, 0].max())
    ymin, ymax = float(verts[:, 1].min()), float(verts[:, 1].max())
    us = np.clip((verts[:, 0] - xmin) / max(xmax - xmin, 1e-3), 0.0, 1.0)
    vs = np.clip((verts[:, 1] - ymin) / max(ymax - ymin, 1e-3), 0.0, 1.0)
    return _write_textured_obj(verts, np.column_stack([us, vs]), faces, out_obj_path, os.path.basename(png_path))


def _make_rgba_cutout_pil(bgr_frame: np.ndarray, obj_mask: np.ndarray):
    from PIL import Image

    ys, xs = np.where(obj_mask > 0)
    if len(xs) < 100:
        return None
    x0, x1 = max(0, int(xs.min()) - 8), min(bgr_frame.shape[1], int(xs.max()) + 8)
    y0, y1 = max(0, int(ys.min()) - 8), min(bgr_frame.shape[0], int(ys.max()) + 8)
    crop_rgb = cv2.cvtColor(bgr_frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    alpha = ((obj_mask[y0:y1, x0:x1] > 0).astype(np.uint8)) * 255
    return Image.fromarray(np.dstack([crop_rgb, alpha]), mode="RGBA")


def _plugin_trellis(
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    target_dims_mm: List[float],
    out_obj_path: str,
) -> Optional[str]:
    """Level-2 Plugin: Microsoft TRELLIS 360-deg Image-to-3D on CUDA GPU."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        from trellis.pipelines import TrellisImageTo3DPipeline

        pil_img = _make_rgba_cutout_pil(bgr_frame, obj_mask)
        if pil_img is None:
            return None
        print("  [3D-PLUGIN:trellis] Running Microsoft TRELLIS 360-deg Image-to-3D...", flush=True)
        pipe = TrellisImageTo3DPipeline.from_pretrained("JeffreyXiang/TRELLIS-image-large")
        pipe.cuda()
        outputs = pipe.run(pil_img, seed=1)
        mesh_out = outputs["mesh"][0].to_trimesh()
        print(f"  [OK] TRELLIS 360-deg mesh generated ({len(mesh_out.vertices)} verts)!", flush=True)
        return _rescale_and_export_3d_mesh(mesh_out, bgr_frame, obj_mask, target_dims_mm, out_obj_path)
    except Exception as e:
        print(f"  [!] TRELLIS plugin unavailable ({e})", flush=True)
        return None


def _plugin_triposg(
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    target_dims_mm: List[float],
    out_obj_path: str,
) -> Optional[str]:
    """Level-2 Plugin: VAST-AI TripoSG 360-deg Image-to-3D on CUDA GPU."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        from triposg.pipelines.pipeline_triposg import TripoSGPipeline

        pil_img = _make_rgba_cutout_pil(bgr_frame, obj_mask)
        if pil_img is None:
            return None
        print("  [3D-PLUGIN:triposg] Running TripoSG 360-deg Image-to-3D...", flush=True)
        pipe = TripoSGPipeline.from_pretrained("VAST-AI/TripoSG").to("cuda", torch.float16)
        mesh_out = pipe(image=pil_img, num_inference_steps=30).meshes[0]
        print(f"  [OK] TripoSG 360-deg mesh generated ({len(mesh_out.vertices)} verts)!", flush=True)
        return _rescale_and_export_3d_mesh(mesh_out, bgr_frame, obj_mask, target_dims_mm, out_obj_path)
    except Exception as e:
        print(f"  [!] TripoSG plugin unavailable ({e})", flush=True)
        return None


LEVEL2_GENERATIVE_PLUGINS: Dict[str, Callable] = {
    "hunyuan3d": _try_hunyuan3d_gpu,
    "trellis": _plugin_trellis,
    "triposg": _plugin_triposg,
}


def reconstruct_object_3d_with_plugins(
    bgr_frame: np.ndarray,
    obj_mask: np.ndarray,
    target_dims_mm: List[float],
    out_obj_path: str,
    object_name: str = "",
    plugin_mode: str = "auto",
) -> Tuple[Optional[str], str]:
    """
    Executes the clean 2-Level 3D Object Reconstruction pipeline:
      - Level 1 (`cad_catalog`): verified CAD asset match scaled to exact metric dims
      - Level 2 (`hunyuan3d` / `trellis` / `triposg`): true 360-deg generative Image-to-3D on GPU
      - Benchmark mode (`all`): runs ALL available Level-1 & Level-2 plugins and exports
        side-by-side variants (`*_workpiece_hunyuan3d.obj`, `*_workpiece_trellis.obj`,
        `*_workpiece_triposg.obj`, `*_workpiece_cad.obj`) for live 1-click 3D comparison
        inside Praxis Studio!

    Returns `(out_obj_path, backend_used)` or `(None, "failed")` if no plugin succeeded.
    """
    os.makedirs(os.path.dirname(out_obj_path), exist_ok=True)
    base_no_ext = os.path.splitext(out_obj_path)[0]

    # Benchmark mode: run ALL plugins and write side-by-side variant .obj files for Studio switcher
    if plugin_mode == "all":
        import shutil
        succeeded: List[Tuple[str, str]] = []
        if object_name:
            cad_var = f"{base_no_ext}_cad.obj"
            if _try_existing_cad_catalog(object_name, target_dims_mm, bgr_frame, obj_mask, cad_var) is not None:
                succeeded.append(("level1_cad", cad_var))
        for pname, fn in LEVEL2_GENERATIVE_PLUGINS.items():
            var_path = f"{base_no_ext}_{pname}.obj"
            if fn(bgr_frame, obj_mask, target_dims_mm, var_path) is not None:
                succeeded.append((f"level2_{pname}", var_path))
        if succeeded:
            # Copy best variant to primary `out_obj_path` (plus .png/.mtl)
            best_name, best_path = succeeded[0]
            for ext in (".obj", ".png", ".mtl"):
                src_f = os.path.splitext(best_path)[0] + ext
                dst_f = base_no_ext + ext
                if os.path.isfile(src_f) and src_f != dst_f:
                    shutil.copy2(src_f, dst_f)
            return out_obj_path, "+".join(s[0] for s in succeeded)
        return None, "failed"

    # Level 1: Verified CAD asset match (unless user explicitly forced a specific generative plugin)
    if plugin_mode in ("auto", "cad_catalog") and object_name:
        cad_res = _try_existing_cad_catalog(object_name, target_dims_mm, bgr_frame, obj_mask, out_obj_path)
        if cad_res is not None:
            return cad_res, "level1_cad_catalog"

    # Level 2: True 360-deg Generative Image-to-3D plugin(s)
    if plugin_mode in LEVEL2_GENERATIVE_PLUGINS:
        order = [plugin_mode]
    else:
        order = ["hunyuan3d", "trellis", "triposg"]

    for name in order:
        fn = LEVEL2_GENERATIVE_PLUGINS[name]
        res = fn(bgr_frame, obj_mask, target_dims_mm, out_obj_path)
        if res is not None:
            return res, f"level2_{name}"

    return None, "failed"
