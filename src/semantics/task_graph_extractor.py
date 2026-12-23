"""
Semantic Task Graph & Atomic Gesture ("Gesteme") Extractor (`src/semantics/task_graph_extractor.py`).

Extracts step-by-step manipulation semantics for every Praxis clip in two grounded stages:
1. **Physics-Grounded Contact-Transition Segmentation (Deterministic, Offline)**:
   Detects contiguous atomic manipulation segments directly from Praxis's per-frame
   object physics state machine (`RESTING_ON_SUPPORT`, `HELD_LH`, `HELD_RH`,
   `HELD_BIMANUAL`, `TOUCHED_ON_SUPPORT`, `NESTED_IN_CONTAINER`, `ROLLING_ON_SUPPORT`)
   combined with object displacement and rotation kinematics.
2. **Multimodal Gemini Vision Semantic Enrichment (Optional, 1 API call per clip)**:
   Renders a compact timestamped keyframe storyboard across segment midpoints and
   queries Gemini Vision (`GEMINI_API_KEY`) to assign canonical skill verbs from a
   controlled taxonomy, human-readable step titles, tool/target bindings, grasp types,
   preconditions/postconditions, and a macro recipe/manual summary.

All outputs are stored directly in clip scene metadata (`task_graph`, `phases`,
`movement_sense`, `pre_condition`, `post_condition`, `vla_prompt`) so Praxis Studio
and the global Skill Library (`data/skill_library/catalog.json`) consume them seamlessly.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# Controlled canonical manipulation primitive taxonomy ("gestemes" / atomic skills)
CANONICAL_SKILLS: Dict[str, Tuple[str, str]] = {
    "approach_reach": ("contact", "Hand approaches an object before physical contact"),
    "point_at": ("inspection", "Finger or hand points at an object without grasping"),
    "present_inspect": ("inspection", "Object rests or is displayed for visual inspection"),
    "grasp_hold": ("contact", "Single hand grasps and stabilizes an object"),
    "hold_bimanual": ("contact", "Both hands hold or stabilize an object simultaneously"),
    "hold_steady": ("contact", "Support hand holds a workpiece steady during tool action"),
    "pick_up": ("transport", "Lift an object off a support surface"),
    "place_on": ("transport", "Set a held object down onto a support surface"),
    "reorient_flip": ("inspection", "Rotate or flip an object in hand to expose another face"),
    "inspect_rotate": ("inspection", "Turn an object in hand(s) to inspect its features"),
    "slide_open": ("articulation", "Slide a sleeve, lid, or drawer open"),
    "slide_close": ("articulation", "Slide a sleeve, lid, or drawer closed"),
    "open_lid": ("articulation", "Lift or hinge open a box lid or cover"),
    "close_lid": ("articulation", "Close a box lid or cover"),
    "extract_from": ("assembly", "Pull or remove an object out of a container or housing"),
    "insert_into": ("assembly", "Insert a part, key, or cylinder into a mating slot"),
    "turn_twist": ("articulation", "Twist or rotate a key, dial, cap, or cylinder core"),
    "unscrew": ("tool_use", "Rotate a fastener counter-clockwise to loosen or remove it"),
    "screw_in": ("tool_use", "Rotate a fastener clockwise to tighten or seat it"),
    "pry_open": ("tool_use", "Use a pry tool or finger leverage to separate clipped parts"),
    "press_push": ("articulation", "Press a button, latch, or push an object along a surface"),
    "pull_apart": ("assembly", "Separate two mated components with bimanual traction"),
    "align_mate": ("assembly", "Align two components prior to insertion or assembly"),
    "pour_tilt": ("tool_use", "Tilt a container to pour or dispense contents"),
    "wipe_clean": ("tool_use", "Wipe or spray/clean a surface"),
    "release_retreat": ("contact", "Release grasp and withdraw hand(s) from the workpiece"),
    "idle_rest": ("inspection", "Static scene with object(s) resting on support"),
    "manipulate_generic": ("contact", "General rigid-body hand manipulation"),
}

SKILL_CATEGORIES: Dict[str, str] = {k: v[0] for k, v in CANONICAL_SKILLS.items()}


def _load_dotenv_if_needed() -> None:
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    for p in (os.path.join(repo_root, ".env"), os.path.join(os.getcwd(), ".env")):
        if not os.path.isfile(p):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k and v and k not in os.environ:
                        os.environ[k] = v
        except Exception:
            pass


def _normalize_skill(raw: str) -> str:
    if not raw:
        return "manipulate_generic"
    key = re.sub(r"[^a-z0-9_]+", "_", str(raw).strip().lower()).strip("_")
    if key in CANONICAL_SKILLS:
        return key
    # Fuzzy keyword mapping into canonical taxonomy
    synonyms = [
        (("unscrew", "loosen_screw"), "unscrew"),
        (("screw", "tighten"), "screw_in"),
        (("pry", "spudger", "unclip", "lever"), "pry_open"),
        (("slide_open", "sleeve", "unbox_slide"), "slide_open"),
        (("slide_close",), "slide_close"),
        (("open_lid", "lift_lid", "open_box", "open"), "open_lid"),
        (("close_lid", "close_box", "close"), "close_lid"),
        (("extract", "remove", "take_out", "pull_out"), "extract_from"),
        (("insert", "put_in", "slot_in", "fit_in"), "insert_into"),
        (("twist", "turn_key", "unlock", "lock", "rotate_key", "turn"), "turn_twist"),
        (("pull_apart", "separate", "detach"), "pull_apart"),
        (("align", "mate", "position_on"), "align_mate"),
        (("pick", "lift", "grab"), "pick_up"),
        (("place", "put_down", "set_down", "drop"), "place_on"),
        (("point", "indicate", "gesture"), "point_at"),
        (("flip", "reorient"), "reorient_flip"),
        (("inspect", "examine", "show", "display"), "inspect_rotate"),
        (("press", "push", "click", "actuate"), "press_push"),
        (("pour", "tilt"), "pour_tilt"),
        (("spray", "wipe", "clean", "lubricate"), "wipe_clean"),
        (("release", "withdraw", "retreat"), "release_retreat"),
        (("approach", "reach"), "approach_reach"),
        (("bimanual", "two_hand"), "hold_bimanual"),
        (("steady", "stabilize"), "hold_steady"),
        (("grasp", "hold"), "grasp_hold"),
        (("rest", "idle", "static"), "idle_rest"),
    ]
    for tokens, target in synonyms:
        if any(tok in key for tok in tokens):
            return target
    return "manipulate_generic"


def _hand_present(joints: Any) -> bool:
    if not isinstance(joints, list) or len(joints) != 21:
        return False
    arr = np.asarray(joints, dtype=np.float64)
    return bool(np.any(np.abs(arr) > 1e-3))


def _frame_signature(
    fr: Dict[str, Any],
    scene_objects: List[Dict[str, Any]],
    frame_idx: int,
    primary_name: str,
) -> Tuple[str, str, str]:
    """
    Returns a compact semantic state tuple `(mode, hands, active_obj_name)` for frame `frame_idx`.
    """
    rh_on = _hand_present(fr.get("rh_joints"))
    lh_on = _hand_present(fr.get("lh_joints"))
    hands_present = "BIMANUAL" if (rh_on and lh_on) else ("RH" if rh_on else ("LH" if lh_on else "NONE"))

    # Inspect per-object physics states at this frame
    held_objs: List[Tuple[str, str]] = []
    touched_objs: List[str] = []
    nested_objs: List[str] = []
    rolling_objs: List[str] = []

    for obj in scene_objects:
        oname = str(obj.get("name") or primary_name)
        t6 = obj.get("trajectory_6dof") or []
        if frame_idx < len(t6) and isinstance(t6[frame_idx], dict):
            st = str(t6[frame_idx].get("physics_state") or "")
        else:
            st = ""
        if st in ("HELD_BIMANUAL", "HELD_RH", "HELD_LH"):
            held_objs.append((st, oname))
        elif st == "TOUCHED_ON_SUPPORT":
            touched_objs.append(oname)
        elif st == "NESTED_IN_CONTAINER":
            nested_objs.append(oname)
        elif st == "ROLLING_ON_SUPPORT":
            rolling_objs.append(oname)

    # Also check primary frame physics_state if scene_objects lacked trajectories
    p_state = str(fr.get("physics_state") or "")
    if not held_objs and p_state in ("HELD_BIMANUAL", "HELD_RH", "HELD_LH"):
        held_objs.append((p_state, primary_name))
    elif not touched_objs and p_state == "TOUCHED_ON_SUPPORT":
        touched_objs.append(primary_name)

    if held_objs:
        # Prioritize bimanual, else first held object
        held_objs.sort(key=lambda x: (0 if x[0] == "HELD_BIMANUAL" else 1))
        st, oname = held_objs[0]
        h_lbl = "BIMANUAL" if st == "HELD_BIMANUAL" else ("RH" if st == "HELD_RH" else "LH")
        if len(held_objs) >= 2 and h_lbl != "BIMANUAL":
            h_lbl = "BIMANUAL"
        return (st, h_lbl, oname)
    if touched_objs:
        return ("TOUCHED_ON_SUPPORT", hands_present, touched_objs[0])
    if nested_objs and hands_present != "NONE":
        return ("NESTED_INTERACTION", hands_present, nested_objs[0])
    if rolling_objs:
        return ("ROLLING_ON_SUPPORT", hands_present, rolling_objs[0])
    if hands_present != "NONE":
        return ("APPROACH_OR_GESTURE", hands_present, primary_name)
    return ("IDLE_ON_SUPPORT", "NONE", primary_name)


def _infer_deterministic_step(
    mode: str,
    hands: str,
    target_obj: str,
    disp_mm: float,
    rot_deg: float,
    prev_mode: Optional[str],
    next_mode: Optional[str],
) -> Tuple[str, str, str, str, str]:
    """
    Maps a physics segment to `(skill, label, precondition, postcondition, grasp_type)`
    using purely deterministic kinematic & contact rules (zero hardcoding).
    """
    if mode == "HELD_BIMANUAL":
        if rot_deg >= 35.0:
            return (
                "inspect_rotate",
                f"Rotate & inspect {target_obj} bimanually",
                f"{target_obj} engaged by both hands",
                f"{target_obj} reoriented ({rot_deg:.0f}°)",
                "bimanual_power_wrap",
            )
        if disp_mm >= 40.0:
            return (
                "hold_bimanual",
                f"Manipulate {target_obj} with both hands",
                f"{target_obj} positioned in bimanual workspace",
                f"{target_obj} repositioned by {disp_mm:.0f} mm",
                "bimanual_power_wrap",
            )
        return (
            "hold_bimanual",
            f"Hold & stabilize {target_obj} bimanually",
            f"{target_obj} accessible on support",
            f"{target_obj} stabilized between both hands",
            "bimanual_power_wrap",
        )

    if mode in ("HELD_RH", "HELD_LH"):
        hand_word = "right hand" if mode == "HELD_RH" else "left hand"
        if prev_mode in ("IDLE_ON_SUPPORT", "APPROACH_OR_GESTURE", "TOUCHED_ON_SUPPORT") and disp_mm >= 25.0:
            return (
                "pick_up",
                f"Pick up {target_obj} ({hand_word})",
                f"{target_obj} resting on support surface",
                f"{target_obj} lifted in {hand_word}",
                "prismatic_pinch",
            )
        if next_mode in ("IDLE_ON_SUPPORT", "TOUCHED_ON_SUPPORT") and disp_mm >= 20.0:
            return (
                "place_on",
                f"Place {target_obj} onto support ({hand_word})",
                f"{target_obj} held in {hand_word}",
                f"{target_obj} placed stably on support",
                "prismatic_pinch",
            )
        if rot_deg >= 30.0:
            return (
                "turn_twist",
                f"Turn / reorient {target_obj} ({hand_word})",
                f"{target_obj} grasped in {hand_word}",
                f"{target_obj} rotated by {rot_deg:.0f}°",
                "prismatic_pinch",
            )
        return (
            "grasp_hold",
            f"Grasp & hold {target_obj} ({hand_word})",
            f"{target_obj} within reach of {hand_word}",
            f"{target_obj} securely held in {hand_word}",
            "prismatic_pinch",
        )

    if mode == "TOUCHED_ON_SUPPORT":
        return (
            "point_at",
            f"Point at / touch {target_obj} on support",
            f"{target_obj} resting on support",
            f"Operator hand indicates or contacts {target_obj}",
            "index_point",
        )

    if mode == "NESTED_INTERACTION":
        return (
            "extract_from",
            f"Interact with nested {target_obj}",
            f"{target_obj} nested inside container",
            f"{target_obj} accessed inside container",
            "prismatic_pinch",
        )

    if mode == "ROLLING_ON_SUPPORT":
        return (
            "press_push",
            f"Slide / roll {target_obj} across support",
            f"{target_obj} on support plane",
            f"{target_obj} translated along support",
            "none",
        )

    if mode == "APPROACH_OR_GESTURE":
        if next_mode in ("HELD_RH", "HELD_LH", "HELD_BIMANUAL", "TOUCHED_ON_SUPPORT"):
            return (
                "approach_reach",
                f"Approach {target_obj}",
                f"Hand(s) entering workspace toward {target_obj}",
                f"Hand(s) aligned at pre-grasp aperture near {target_obj}",
                "pre_grasp",
            )
        if prev_mode in ("HELD_RH", "HELD_LH", "HELD_BIMANUAL", "TOUCHED_ON_SUPPORT"):
            return (
                "release_retreat",
                f"Release & withdraw from {target_obj}",
                f"Manipulation of {target_obj} completed",
                f"Hand(s) withdrawn from {target_obj}",
                "none",
            )
        return (
            "present_inspect",
            f"Present / gesture near {target_obj}",
            f"{target_obj} visible in workspace",
            f"Operator hand(s) active in workspace",
            "none",
        )

    return (
        "present_inspect",
        f"Display {target_obj} on support",
        f"{target_obj} resting undisturbed on support",
        f"{target_obj} ready for next manipulation step",
        "none",
    )


def segment_physics_events(
    traj_data: Dict[str, Any],
    min_segment_sec: float = 0.6,
    max_segments: int = 10,
) -> List[Dict[str, Any]]:
    """
    Deterministically segments a trajectory into contiguous atomic manipulation steps
    driven by Praxis's per-frame object physics states and 3D kinematics.
    """
    frames = traj_data.get("frames") or []
    fps = float(traj_data.get("fps") or 30.0)
    if fps <= 0:
        fps = 30.0
    n_frames = len(frames)
    if n_frames == 0:
        return []

    scene_objects = traj_data.get("scene_objects") or []
    primary_name = str(traj_data.get("workpiece_name") or "Workpiece")

    # 1. Compute per-frame signature
    sigs: List[Tuple[str, str, str]] = [
        _frame_signature(frames[i], scene_objects, i, primary_name)
        for i in range(n_frames)
    ]

    # 2. Run-length encode contiguous runs
    raw_runs: List[Dict[str, Any]] = []
    start = 0
    for i in range(1, n_frames + 1):
        if i == n_frames or sigs[i] != sigs[start]:
            mode, hands, obj_name = sigs[start]
            raw_runs.append({
                "frame_start": start,
                "frame_end": i - 1,
                "mode": mode,
                "hands": hands,
                "target_object": obj_name,
            })
            start = i

    # 3. Hysteresis merge: absorb micro-segments shorter than min_segment_sec into neighbor
    min_frames = max(3, int(round(min_segment_sec * fps)))
    changed = True
    while changed and len(raw_runs) > 1:
        changed = False
        # Find shortest run below threshold
        shortest_idx = None
        shortest_len = min_frames
        for idx, r in enumerate(raw_runs):
            rlen = r["frame_end"] - r["frame_start"] + 1
            if rlen < shortest_len:
                shortest_len = rlen
                shortest_idx = idx
        if shortest_idx is None:
            break
        # Merge into longer neighbor (preferring same mode)
        left_ok = shortest_idx > 0
        right_ok = shortest_idx < len(raw_runs) - 1
        if left_ok and right_ok:
            l_len = raw_runs[shortest_idx - 1]["frame_end"] - raw_runs[shortest_idx - 1]["frame_start"]
            r_len = raw_runs[shortest_idx + 1]["frame_end"] - raw_runs[shortest_idx + 1]["frame_start"]
            merge_left = l_len >= r_len
        else:
            merge_left = left_ok
        if merge_left:
            raw_runs[shortest_idx - 1]["frame_end"] = raw_runs[shortest_idx]["frame_end"]
            raw_runs.pop(shortest_idx)
        else:
            raw_runs[shortest_idx + 1]["frame_start"] = raw_runs[shortest_idx]["frame_start"]
            raw_runs.pop(shortest_idx)
        # Coalesce adjacent identical modes
        merged: List[Dict[str, Any]] = []
        for r in raw_runs:
            if merged and merged[-1]["mode"] == r["mode"] and merged[-1]["target_object"] == r["target_object"]:
                merged[-1]["frame_end"] = r["frame_end"]
            else:
                merged.append(r)
        raw_runs = merged
        changed = True

    # 4. Cap at max_segments by merging shortest consecutive runs, then coalesce identical neighbors
    while len(raw_runs) > max_segments:
        shortest_idx = min(
            range(len(raw_runs)),
            key=lambda i: raw_runs[i]["frame_end"] - raw_runs[i]["frame_start"],
        )
        if shortest_idx > 0:
            raw_runs[shortest_idx - 1]["frame_end"] = raw_runs[shortest_idx]["frame_end"]
            raw_runs.pop(shortest_idx)
        else:
            raw_runs[1]["frame_start"] = raw_runs[0]["frame_start"]
            raw_runs.pop(0)
        coalesced: List[Dict[str, Any]] = []
        for r in raw_runs:
            if coalesced and coalesced[-1]["mode"] == r["mode"] and coalesced[-1]["target_object"] == r["target_object"]:
                coalesced[-1]["frame_end"] = r["frame_end"]
            else:
                coalesced.append(r)
        raw_runs = coalesced

    # 5. Compute kinematic displacement & rotation per segment and emit structured steps
    steps: List[Dict[str, Any]] = []
    for idx, r in enumerate(raw_runs):
        f0, f1 = int(r["frame_start"]), int(r["frame_end"])
        p0 = np.asarray(frames[f0].get("workpiece_pos") or [0.0, 0.0, 0.0], dtype=np.float64)
        p1 = np.asarray(frames[f1].get("workpiece_pos") or [0.0, 0.0, 0.0], dtype=np.float64)
        disp_mm = float(np.linalg.norm(p1 - p0))
        r0 = np.asarray(frames[f0].get("workpiece_rot_deg") or [0.0, 0.0, 0.0], dtype=np.float64)
        r1 = np.asarray(frames[f1].get("workpiece_rot_deg") or [0.0, 0.0, 0.0], dtype=np.float64)
        rot_deg = float(np.linalg.norm(r1 - r0))

        prev_mode = raw_runs[idx - 1]["mode"] if idx > 0 else None
        next_mode = raw_runs[idx + 1]["mode"] if idx + 1 < len(raw_runs) else None

        skill, label, pre, post, grasp_type = _infer_deterministic_step(
            r["mode"], r["hands"], r["target_object"], disp_mm, rot_deg, prev_mode, next_mode
        )
        t0 = round(f0 / fps, 1)
        t1 = round((f1 + 1) / fps, 1)
        steps.append({
            "step_idx": idx + 1,
            "frame_start": f0,
            "frame_end": f1,
            "t_start": t0,
            "t_end": t1,
            "time_range": f"{t0:.1f}s - {t1:.1f}s",
            "skill": skill,
            "category": SKILL_CATEGORIES.get(skill, "contact"),
            "name": f"{idx + 1}. {label}",
            "hands": r["hands"],
            "tool": "none",
            "target_object": r["target_object"],
            "physics_mode": r["mode"],
            "displacement_mm": round(disp_mm, 1),
            "rotation_deg": round(rot_deg, 1),
            "precondition": pre,
            "postcondition": post,
            "grasp_type": grasp_type,
            "source": "physics_state_machine",
        })
    return steps


def _build_storyboard_jpeg(
    video_path: str,
    steps: List[Dict[str, Any]],
    tile_w: int = 320,
    tile_h: int = 180,
) -> Optional[bytes]:
    """
    Renders a single numbered storyboard grid showing the midpoint frame of each
    detected physical segment (up to 12 tiles) so Gemini Vision sees the complete
    manipulation sequence in one single API call.
    """
    if not video_path or not os.path.isfile(video_path) or not steps:
        return None
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    tiles: List[np.ndarray] = []
    for st in steps[:12]:
        mid = int((st["frame_start"] + st["frame_end"]) // 2)
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        tile = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        # Stamp step index, time range, and hands badge
        badge = f"Step {st['step_idx']} ({st['t_start']:.1f}s-{st['t_end']:.1f}s) [{st['hands']}]"
        cv2.rectangle(tile, (0, 0), (tile_w, 22), (15, 23, 42), -1)
        cv2.putText(
            tile,
            badge,
            (6, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (56, 189, 248),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)
    cap.release()

    if not tiles:
        return None

    cols = min(3, len(tiles))
    rows = int(np.ceil(len(tiles) / float(cols)))
    grid = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        grid[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = tile

    ok_enc, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return buf.tobytes() if ok_enc else None


def _call_gemini_task_graph(
    storyboard_jpg: bytes,
    steps: List[Dict[str, Any]],
    scene_object_names: List[str],
    workpiece_name: str,
    timeout_sec: int = 35,
) -> Optional[Dict[str, Any]]:
    """
    Sends 1 multimodal Gemini Vision request with the numbered storyboard and
    physical segment table, returning structured recipe + per-step semantic labels.
    """
    _load_dotenv_if_needed()
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    if not api_key:
        return None

    allowed_skills = ", ".join(sorted(CANONICAL_SKILLS.keys()))
    seg_lines = "\n".join(
        f"- Step {s['step_idx']}: {s['time_range']} | physics={s['physics_mode']} | hands={s['hands']} | target={s['target_object']}"
        for s in steps[:12]
    )
    obj_list = ", ".join(scene_object_names) if scene_object_names else workpiece_name

    prompt = (
        "You are a robotics manipulation task-graph analyst. "
        "This numbered storyboard shows sequential manipulation steps from a single tabletop video clip.\n"
        f"Known 3D objects in scene (from Opsis): {obj_list}\n"
        f"Detected physical contact segments:\n{seg_lines}\n\n"
        f"Allowed canonical skill verbs (STRICT — pick ONLY from this list): {allowed_skills}\n\n"
        "Return ONLY valid JSON (no markdown fences) with this exact schema:\n"
        "{\n"
        '  "recipe_title": "Short English task/manual title (e.g. Unbox Victorinox Collector Knife)",\n'
        '  "domain": "one of: unboxing, locksmithing, electronics_repair, puzzle, kitchen, maintenance, assembly, general",\n'
        '  "summary": "One concise sentence describing the full sequence of actions.",\n'
        '  "steps": [\n'
        "    {\n"
        '      "step_idx": 1,\n'
        '      "skill": "canonical_skill_from_allowed_list",\n'
        '      "label": "Concise English action phrase (4-9 words)",\n'
        '      "tool": "tool object name or none",\n'
        '      "target_object": "primary object acted upon",\n'
        '      "precondition": "Short physical state before this step",\n'
        '      "postcondition": "Short physical state after this step",\n'
        '      "grasp_type": "one of: bimanual_power_wrap, prismatic_pinch, power_grasp, index_point, pre_grasp, none"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Emit one entry in `steps` for each numbered Step 1..N in the storyboard, in order."
    )

    env_model = os.environ.get("GEMINI_VISION_MODEL", "").strip()
    models = [
        m for m in (env_model, "gemini-2.5-flash", "gemini-flash-latest", "gemini-2.5-flash-lite")
        if m
    ]
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": base64.b64encode(storyboard_jpg).decode("ascii"),
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.15,
            "responseMimeType": "application/json",
        },
    }
    body = json.dumps(payload).encode("utf-8")

    for model_name in models:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(model_name)}:generateContent?key={urllib.parse.quote(api_key)}"
        )
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                cands = raw.get("candidates") or []
                if not cands:
                    break
                parts = (cands[0].get("content") or {}).get("parts") or []
                txt = "".join(str(p.get("text") or "") for p in parts).strip()
                # Strip accidental markdown code fences
                txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.DOTALL).strip()
                parsed = json.loads(txt)
                if isinstance(parsed, dict) and isinstance(parsed.get("steps"), list):
                    parsed["_gemini_model"] = model_name
                    return parsed
                break
            except urllib.error.HTTPError as he:
                if he.code in (401, 403):
                    return None
                if he.code == 429 and attempt == 0:
                    time.sleep(2.5)
                    continue
                if he.code in (400, 404):
                    break
                break
            except Exception:
                break
    return None


def extract_semantic_task_graph(
    traj_data: Dict[str, Any],
    video_path: str = "",
    use_gemini: bool = True,
    min_segment_sec: float = 0.6,
    max_segments: int = 10,
) -> Dict[str, Any]:
    """
    Extracts the complete step-by-step semantic task graph ("recipe / manual")
    and atomic gesture sequence ("gestemes") for a Praxis trajectory.

    Returns a JSON-serializable `task_graph` dict containing:
    - `recipe_title`, `domain`, `summary`, `provider`
    - `skill_sequence`: ordered list of canonical skill verbs
    - `steps`: full per-step semantic records (also directly usable as Studio `phases`)
    - `pre_condition`, `post_condition`, `movement_sense`, `vla_prompt`
    """
    workpiece_name = str(traj_data.get("workpiece_name") or "Workpiece")
    scene_objects = traj_data.get("scene_objects") or []
    obj_names = []
    for o in scene_objects:
        n = str(o.get("name") or "").strip()
        if n and n not in obj_names:
            obj_names.append(n)
    if not obj_names:
        obj_names = [workpiece_name]

    steps = segment_physics_events(
        traj_data,
        min_segment_sec=min_segment_sec,
        max_segments=max_segments,
    )

    recipe_title = f"Manipulate {workpiece_name}"
    domain = "general"
    summary = (
        f"Physical manipulation of {workpiece_name} across {len(steps)} "
        f"contact-grounded gesture step(s)."
    )
    provider = "physics_state_machine"

    if use_gemini and video_path and steps:
        storyboard = _build_storyboard_jpeg(video_path, steps)
        if storyboard:
            g_res = _call_gemini_task_graph(storyboard, steps, obj_names, workpiece_name)
            if g_res:
                recipe_title = str(g_res.get("recipe_title") or recipe_title).strip()
                domain = str(g_res.get("domain") or domain).strip().lower()
                summary = str(g_res.get("summary") or summary).strip()
                provider = f"gemini_vision:{g_res.get('_gemini_model', 'gemini')}"

                g_by_idx = {}
                for gs in (g_res.get("steps") or []):
                    if isinstance(gs, dict) and gs.get("step_idx") is not None:
                        try:
                            g_by_idx[int(gs["step_idx"])] = gs
                        except Exception:
                            pass

                for st in steps:
                    gs = g_by_idx.get(st["step_idx"])
                    if not gs:
                        continue
                    skill = _normalize_skill(str(gs.get("skill") or st["skill"]))
                    lbl = str(gs.get("label") or "").strip()
                    st["skill"] = skill
                    st["category"] = SKILL_CATEGORIES.get(skill, "contact")
                    if lbl:
                        st["name"] = f"{st['step_idx']}. {lbl}"
                    if gs.get("tool"):
                        st["tool"] = str(gs["tool"]).strip()
                    if gs.get("target_object"):
                        st["target_object"] = str(gs["target_object"]).strip()
                    if gs.get("precondition"):
                        st["precondition"] = str(gs["precondition"]).strip()
                    if gs.get("postcondition"):
                        st["postcondition"] = str(gs["postcondition"]).strip()
                    if gs.get("grasp_type"):
                        st["grasp_type"] = str(gs["grasp_type"]).strip()
                    st["source"] = provider

    skill_sequence = [s["skill"] for s in steps]
    pre_cond = steps[0]["precondition"] if steps else f"{workpiece_name} resting on support."
    post_cond = steps[-1]["postcondition"] if steps else f"{workpiece_name} manipulated."
    movement_sense = " -> ".join(skill_sequence) if skill_sequence else "manipulate_generic"
    vla_prompt = f"{recipe_title}: {summary}"

    return {
        "schema_version": "1.0",
        "clip_id": str(traj_data.get("clip_id") or ""),
        "recipe_title": recipe_title,
        "domain": domain,
        "summary": summary,
        "provider": provider,
        "objects": obj_names,
        "skill_sequence": skill_sequence,
        "num_steps": len(steps),
        "steps": steps,
        "pre_condition": pre_cond,
        "post_condition": post_cond,
        "movement_sense": movement_sense,
        "vla_prompt": vla_prompt,
    }
