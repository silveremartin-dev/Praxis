"""
Dynamic Multi-Object Scene Registry (`src/dynamics/scene_object_registry.py`).

Implements periodic, contact-triggered multi-object discovery and lifecycle tracking
under the physical constraint `<= 1 active object per hand` (RH slot, LH slot, or
shared BIMANUAL slot).

Handles complex real-world manipulation scenes where:
- Multiple objects are present on the tabletop at `t = 0` OR enter mid-clip / late-clip
  (e.g. unboxing a box, adding a spray straw, picking up a glass jar with LH while holding
  a WD-40 spray can with RH).
- Every detected object receives full robot-ready context:
  * `object_id`, `name`, `role` (`workpiece | tool | container | accessory`), `function`
  * `held_by` (`RH | LH | BIMANUAL | TABLETOP`)
  * `t_appear_sec`, `t_disappear_sec`, `frame_appear`, `frame_disappear`
  * Grounded physical specs: `mass_g`, `dims_mm`, `material`, `min_grip_force_n`
  * Per-frame 6-DoF pose trajectory coupled to its holding hand (so secondary objects
    render and move in sync with LH/RH inside Praxis Studio 3D).
"""

from dataclasses import asdict, dataclass, field
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from src.dynamics.visual_object_identifier import VisualObjectIdentifier
from src.dynamics.web_physical_grounding import PhysicalSpecResolver


# Domain-agnostic functional affordance priors for robot VLA context
FUNCTION_PRIORS: List[Tuple[List[str], str, str]] = [
    (["wd-40", "wd40", "spray", "aerosol"], "container", "pressurized_liquid_dispensing"),
    (["padlock", "master lock", "abus", "american lock", "cylinder", "lock"], "workpiece", "mechanical_lock_actuation"),
    (["key", "pick", "tension", "wrench", "screwdriver", "pliers"], "tool", "precision_torque_or_insertion"),
    (["straw", "nozzle", "tube", "cap", "lid"], "accessory", "nozzle_attachment_or_closure"),
    (["jar", "cup", "mug", "bowl", "pot", "bottle", "can"], "container", "liquid_or_solid_containment"),
    (["spoon", "spatula", "knife", "fork"], "tool", "scooping_or_transfer"),
    (["box", "carton", "package", "pouch", "bag"], "container", "packaging_or_unboxing"),
    (["cube", "rubik", "puzzle"], "workpiece", "bimanual_rotational_manipulation"),
    (["controller", "dualsense", "ps5", "phone", "remote"], "workpiece", "bimanual_electronic_handling"),
]


def infer_role_and_function(object_name: str, default_role: str = "workpiece") -> Tuple[str, str]:
    """Infers semantic role and robotic functional affordance from an object's name."""
    q = (object_name or "").lower()
    for keywords, role, fn in FUNCTION_PRIORS:
        if any(kw in q for kw in keywords):
            return role, fn
    return default_role, "rigid_tabletop_manipulation"


@dataclass
class SceneObjectRecord:
    """Complete physical, temporal, and semantic record for one object in a clip."""

    object_id: str
    name: str
    role: str  # workpiece | tool | container | accessory
    function: str
    held_by: str  # RH | LH | BIMANUAL | TABLETOP
    t_appear_sec: float
    t_disappear_sec: float
    frame_appear: int
    frame_disappear: int
    mass_g: float
    dims_mm: List[float]
    material: str
    min_grip_force_n: float
    provider: str = "catalog_fallback"
    confidence: float = 0.70
    obj_url: Optional[str] = None
    color_hex: str = "#38bdf8"
    intervals: List[Dict] = field(default_factory=list)  # Multiple [{t_in, t_out, frame_in, frame_out}, ...]
    multi_angle_count: int = 1
    trajectory_6dof: List[Dict] = field(default_factory=list)

    def to_metadata_dict(self) -> Dict:
        """Compact JSON metadata (without heavy per-frame trajectory) for Scene Info UI."""
        d = asdict(self)
        d.pop("trajectory_6dof", None)
        return d

    def to_full_dict(self) -> Dict:
        """Full record including per-frame 6-DoF pose for 3D Studio rendering."""
        return asdict(self)


class DynamicSceneObjectRegistry:
    """
    Tracks all objects that enter and interact with the operator's hands across a clip,
    enforcing the physical invariant `<= 1 active object per hand`.
    """

    def __init__(self, allow_web_lookup: bool = True):
        self.allow_web_lookup = allow_web_lookup
        self.identifier = VisualObjectIdentifier()
        self.resolver = PhysicalSpecResolver(allow_web_lookup=allow_web_lookup)

    @staticmethod
    def _build_hand_coupled_trajectory(
        hand_3d: List[List[List[float]]],
        frame_start: int,
        frame_end: int,
        dims_mm: List[float],
    ) -> List[Dict]:
        """
        Generates a smooth 6-DoF trajectory anchored in the holding hand's grasp pocket
        (midpoint of thumb tip [4] and index tip [8] offset slightly inward toward palm [9])
        for `[frame_start, frame_end]`.
        """
        traj: List[Dict] = []
        n = len(hand_3d)
        last_pos = [0.0, 0.0, 0.0]
        last_quat = [0.0, 0.0, 0.0, 1.0]
        for i in range(n):
            if i < frame_start or i > frame_end:
                traj.append({"visible": False, "pos": last_pos, "quat": last_quat})
                continue
            pts = hand_3d[i]
            if pts and len(pts) == 21 and any(abs(v) > 1e-3 for p in pts for v in p):
                arr = np.asarray(pts, dtype=np.float64)
                pinch = 0.4 * arr[4] + 0.4 * arr[8] + 0.2 * arr[9]
                y_ax = arr[9] - arr[0]
                x_ax = arr[5] - arr[17]
                ny, nx = float(np.linalg.norm(y_ax)), float(np.linalg.norm(x_ax))
                if ny > 5.0 and nx > 5.0:
                    y_ax /= ny
                    x_ax /= nx
                    z_ax = np.cross(x_ax, y_ax)
                    nz = float(np.linalg.norm(z_ax))
                    if nz > 1e-4:
                        z_ax /= nz
                        x_ax = np.cross(y_ax, z_ax)
                        q = Rot.from_matrix(np.column_stack([x_ax, y_ax, z_ax])).as_quat()
                        last_quat = [round(float(v), 5) for v in q]
                last_pos = [round(float(v), 2) for v in pinch]
            traj.append({"visible": True, "pos": last_pos, "quat": last_quat})
        return traj

    def build_registry(
        self,
        video_path: str,
        fps: float,
        n_frames: int,
        primary_name: str,
        primary_dims_mm: List[float],
        primary_mass_g: float,
        primary_material: str,
        primary_obj_url: Optional[str],
        rh_3d: List[List[List[float]]],
        lh_3d: List[List[List[float]]],
        rh_2d: List[List[List[float]]],
        lh_2d: List[List[List[float]]],
        grasp_summary: Optional[Dict] = None,
        secondary_hints: Optional[List[str]] = None,
        visual_match: Optional[Dict] = None,
        clip_id: str = "",
        models_dir: str = "",
        reconstruct_secondary_3d: bool = False,
        object_3d_plugin: str = "auto",
    ) -> List[SceneObjectRecord]:
        """
        Builds the complete multi-object registry for a clip:
        1. Registers the primary manipulated workpiece (`obj_0`) with its full lifecycle
           and grasp holder (`RH`, `LH`, or `BIMANUAL`).
        2. Scans periodic hand-contact snapshots across the clip (`interval_sec=2.0`) to
           detect secondary objects held by the complementary hand (respecting `<= 1 object
           per hand`, e.g. LH holding a jar/padlock while RH holds a spray can/tool) or
           appearing later in the clip.
        """
        dur_sec = round(n_frames / max(fps, 1.0), 2)
        p_role, p_fn = infer_role_and_function(primary_name, default_role="workpiece")
        p_holder = (grasp_summary or {}).get("primary_holder", "BIMANUAL")
        if p_holder == "NONE":
            p_holder = "TABLETOP"
        p_grip = round(float(primary_mass_g) * 0.00981 / 0.45 * 1.5, 2)

        records: List[SceneObjectRecord] = [
            SceneObjectRecord(
                object_id="obj_0",
                name=primary_name,
                role=p_role,
                function=p_fn,
                held_by=p_holder,
                t_appear_sec=0.0,
                t_disappear_sec=dur_sec,
                frame_appear=0,
                frame_disappear=max(0, n_frames - 1),
                mass_g=round(float(primary_mass_g), 1),
                dims_mm=[round(float(v), 1) for v in primary_dims_mm],
                material=primary_material or "rigid_composite",
                min_grip_force_n=p_grip,
                provider=(visual_match or {}).get("provider", "catalog_fallback"),
                confidence=float((visual_match or {}).get("confidence", 0.75)),
                obj_url=primary_obj_url,
                color_hex="#38bdf8",
                intervals=[{"t_in": 0.0, "t_out": dur_sec, "frame_in": 0, "frame_out": max(0, n_frames - 1)}],
                multi_angle_count=1,
                trajectory_6dof=[],  # Primary object uses top-level `frames[i].workpiece_pos/quat`
            )
        ]

        # Stage A: Florence-2 zero-shot periodic multi-object discovery -> Gemini Vision grounding
        # Discovers ALL objects across the clip (including objects appearing mid-clip or late-clip)
        florence_objs = []
        if video_path and os.path.isfile(video_path):
            try:
                from src.dynamics.florence2_detector import Florence2ObjectDetector
                florence_objs = Florence2ObjectDetector().scan_video_objects(
                    video_path, interval_sec=2.5, max_frames=12
                )
            except Exception:
                florence_objs = []

        if florence_objs:
            palette = ["#a78bfa", "#f59e0b", "#34d399", "#f472b6", "#fb7185", "#60a5fa"]
            seen_low = {primary_name.lower()}
            comp_hand_default = "LH" if p_holder == "RH" else ("RH" if p_holder == "LH" else "LH")
            for idx_f, fo in enumerate(florence_objs[:6]):
                f_label = fo["label"]
                f_prov = "florence2_od"
                f_conf = 0.72
                est_mass = None
                est_dims = None
                # Refine Florence-2 crop with Gemini Vision / Google Vision for exact model, weight & dims
                live_m = (
                    self.identifier._query_gemini_vision(fo["crop_jpeg"], fo["best_frame_idx"])
                    or self.identifier._query_google_vision_web_detection(fo["crop_jpeg"], fo["best_frame_idx"])
                )
                if live_m:
                    f_label = live_m.identified_name
                    f_prov = f"florence2+{live_m.provider}"
                    f_conf = live_m.confidence
                    est_mass = live_m.estimated_mass_g
                    est_dims = list(live_m.estimated_dims_mm) if live_m.estimated_dims_mm else None

                if f_label.lower() in seen_low:
                    continue
                seen_low.add(f_label.lower())
                spec = self.resolver.resolve(f_label, visual_dims_mm=est_dims)
                final_mass = est_mass if (est_mass is not None and spec.source == "volumetric_density_estimate") else spec.mass_g
                s_role, s_fn = infer_role_and_function(f_label, default_role="tool")
                f_start = int(fo["frame_appear"])
                f_end = int(fo["frame_disappear"])
                if f_end <= f_start:
                    f_end = min(n_frames - 1, f_start + int(fps * 2.5))
                holder = comp_hand_default if idx_f == 0 else "TABLETOP"
                h_track = (lh_3d if holder == "LH" else rh_3d) if holder in ("LH", "RH") else []
                obj_idx = len(records)
                sec_obj_url = None
                if (
                    reconstruct_secondary_3d
                    and holder in ("LH", "RH")
                    and clip_id
                    and models_dir
                    and fo.get("best_bbox")
                ):
                    from src.pose_extraction.sam2_object_reconstructor import reconstruct_secondary_object_sam2
                    sec_obj_path = os.path.join(models_dir, f"{clip_id}_obj{obj_idx}.obj")
                    built = reconstruct_secondary_object_sam2(
                        video_path=video_path,
                        bbox_xyxy=fo["best_bbox"],
                        best_frame_idx=int(fo.get("best_frame_idx", f_start)),
                        dims_mm=list(spec.dims_mm),
                        out_obj_path=sec_obj_path,
                        object_name=f_label,
                        object_3d_plugin=object_3d_plugin,
                    )
                    if built and os.path.isfile(built):
                        sec_obj_url = f"/data/models/{clip_id}_obj{obj_idx}.obj"

                records.append(
                    SceneObjectRecord(
                        object_id=f"obj_{obj_idx}",
                        name=f_label,
                        role=s_role,
                        function=s_fn,
                        held_by=holder,
                        t_appear_sec=round(f_start / max(fps, 1.0), 2),
                        t_disappear_sec=round(f_end / max(fps, 1.0), 2),
                        frame_appear=f_start,
                        frame_disappear=f_end,
                        mass_g=round(float(final_mass), 1),
                        dims_mm=[round(float(v), 1) for v in spec.dims_mm],
                        material=spec.material,
                        min_grip_force_n=round(float(final_mass) * 0.00981 / max(spec.friction_coeff, 0.15) * 1.5, 2),
                        provider=f_prov,
                        confidence=round(float(f_conf), 3),
                        obj_url=sec_obj_url,
                        color_hex=palette[idx_f % len(palette)],
                        intervals=fo.get("intervals") or [{"t_in": round(f_start / max(fps, 1.0), 2), "t_out": round(f_end / max(fps, 1.0), 2), "frame_in": f_start, "frame_out": f_end}],
                        multi_angle_count=len(fo.get("multi_angle_crops") or [1]),
                        trajectory_6dof=(
                            self._build_hand_coupled_trajectory(h_track, f_start, f_end, list(spec.dims_mm))
                            if h_track else []
                        ),
                    )
                )
            return records

        # Stage B (CPU / offline fallback): Periodic contact-snapshot scan to detect secondary objects
        # held by the complementary hand (enforcing `<= 1 object per hand`)
        snapshots = []
        if video_path and os.path.isfile(video_path):
            try:
                snapshots = self.identifier.extract_contact_object_snapshots(
                    video_path, rh_2d=rh_2d, lh_2d=lh_2d, interval_sec=2.0, max_snapshots=12
                )
            except Exception:
                snapshots = []

        # Determine if the complementary hand holds an independent secondary object (hands separated > 110 mm)
        comp_hand = "LH" if p_holder == "RH" else ("RH" if p_holder == "LH" else None)
        comp_snaps = [s for s in snapshots if comp_hand and s.get("hand") == comp_hand]

        # Check 3D separation between RH and LH to confirm a distinct secondary object vs shared bimanual grasp
        sep_frames = []
        for i in range(min(len(rh_3d), len(lh_3d))):
            r_p, l_p = rh_3d[i], lh_3d[i]
            if r_p and l_p and len(r_p) == 21 and len(l_p) == 21:
                ra, la = np.asarray(r_p, dtype=np.float64), np.asarray(l_p, dtype=np.float64)
                if np.any(np.abs(ra) > 1e-3) and np.any(np.abs(la) > 1e-3):
                    if float(np.linalg.norm(ra[9] - la[9])) > 115.0:
                        sep_frames.append(i)

        # Build secondary object entries from explicit secondary_hints OR complementary-hand contact snapshots
        sec_names = [s.strip() for s in (secondary_hints or []) if s and s.strip().lower() not in ("none", "unknown", "")]
        if not sec_names and comp_snaps and len(sep_frames) >= max(5, int(n_frames * 0.10)):
            # Try to visually identify the secondary object on the sharpest complementary-hand crop
            best_snap = max(comp_snaps, key=lambda s: s.get("edge_density", 0.0))
            sec_label = f"Secondary Object ({comp_hand})"
            sec_provider = "contact_snapshot"
            sec_conf = 0.60
            # If a live Vision/Gemini key is configured, identify directly from the cropped JPEG bytes!
            live_m = (
                self.identifier._query_google_vision_web_detection(best_snap["jpeg_bytes"], best_snap["frame_idx"])
                or self.identifier._query_gemini_vision(best_snap["jpeg_bytes"], best_snap["frame_idx"])
            )
            if live_m and live_m.identified_name.lower() != primary_name.lower():
                sec_label = live_m.identified_name
                sec_provider = live_m.provider
                sec_conf = live_m.confidence

            spec = self.resolver.resolve(sec_label)
            f_start = int(min(s["frame_idx"] for s in comp_snaps))
            f_end = int(max(s["frame_idx"] for s in comp_snaps))
            if f_end <= f_start:
                f_end = min(n_frames - 1, f_start + int(fps * 3.0))
            s_role, s_fn = infer_role_and_function(spec.name, default_role="tool")
            h_track = lh_3d if comp_hand == "LH" else rh_3d
            records.append(
                SceneObjectRecord(
                    object_id="obj_1",
                    name=spec.name,
                    role=s_role,
                    function=s_fn,
                    held_by=comp_hand,
                    t_appear_sec=round(f_start / max(fps, 1.0), 2),
                    t_disappear_sec=round(f_end / max(fps, 1.0), 2),
                    frame_appear=f_start,
                    frame_disappear=f_end,
                    mass_g=round(float(spec.mass_g), 1),
                    dims_mm=[round(float(v), 1) for v in spec.dims_mm],
                    material=spec.material,
                    min_grip_force_n=round(float(spec.mass_g) * 0.00981 / max(spec.friction_coeff, 0.15) * 1.5, 2),
                    provider=sec_provider,
                    confidence=sec_conf,
                    obj_url=None,
                    color_hex="#a78bfa",
                    trajectory_6dof=self._build_hand_coupled_trajectory(h_track, f_start, f_end, list(spec.dims_mm)),
                )
            )
        else:
            palette = ["#a78bfa", "#f59e0b", "#34d399", "#f472b6"]
            for idx_s, s_name in enumerate(sec_names):
                spec = self.resolver.resolve(s_name)
                s_role, s_fn = infer_role_and_function(spec.name, default_role="tool")
                holder = comp_hand or ("LH" if idx_s % 2 == 0 else "RH")
                h_track = lh_3d if holder == "LH" else rh_3d
                records.append(
                    SceneObjectRecord(
                        object_id=f"obj_{idx_s + 1}",
                        name=spec.name,
                        role=s_role,
                        function=s_fn,
                        held_by=holder,
                        t_appear_sec=0.0,
                        t_disappear_sec=dur_sec,
                        frame_appear=0,
                        frame_disappear=max(0, n_frames - 1),
                        mass_g=round(float(spec.mass_g), 1),
                        dims_mm=[round(float(v), 1) for v in spec.dims_mm],
                        material=spec.material,
                        min_grip_force_n=round(float(spec.mass_g) * 0.00981 / max(spec.friction_coeff, 0.15) * 1.5, 2),
                        provider="scene_registry",
                        confidence=0.72,
                        obj_url=None,
                        color_hex=palette[idx_s % len(palette)],
                        trajectory_6dof=self._build_hand_coupled_trajectory(h_track, 0, max(0, n_frames - 1), list(spec.dims_mm)),
                    )
                )

        return records
