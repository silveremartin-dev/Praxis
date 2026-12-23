"""
Global Manipulation Skill Library ("Gesteme Catalog") (`src/semantics/skill_library.py`).

Mirrors Opsis's `data/object_library/catalog.json` for manipulation actions:
aggregates all per-clip semantic task graphs into a unified, cross-video
`data/skill_library/catalog.json` indexing canonical skills (`slide_open`,
`extract_from`, `insert_into`, `turn_twist`, `pick_up`, `pry_open`, etc.),
their certified 3D trajectory segments, manipulated Opsis objects, tools,
grasp taxonomies, and macro clip recipes.
"""

from __future__ import annotations

from datetime import datetime, timezone
import glob
import json
import os
from typing import Any, Dict, List, Optional

from src.semantics.task_graph_extractor import CANONICAL_SKILLS, SKILL_CATEGORIES

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_SKILL_LIBRARY_PATH = os.path.join(REPO_ROOT, "data", "skill_library", "catalog.json")


def build_skill_library_catalog(
    processed_dir: Optional[str] = None,
    clips_dir: Optional[str] = None,
    out_path: str = DEFAULT_SKILL_LIBRARY_PATH,
) -> Dict[str, Any]:
    """
    Scans all Praxis trajectory JSONs containing `task_graph` and compiles the
    global Skill Library (`data/skill_library/catalog.json`).
    """
    processed_dir = processed_dir or os.path.join(REPO_ROOT, "data", "processed")
    clips_dir = clips_dir or os.path.join(REPO_ROOT, "data", "clips")

    traj_files = sorted(glob.glob(os.path.join(processed_dir, "yt_*_trajectory.json")))
    skills_index: Dict[str, Dict[str, Any]] = {}
    recipes: List[Dict[str, Any]] = []

    total_clips = 0
    certified_clips = 0
    total_instances = 0

    for tp in traj_files:
        try:
            with open(tp, "r", encoding="utf-8") as f:
                td = json.load(f)
        except Exception:
            continue

        cid = str(td.get("clip_id") or os.path.basename(tp).replace("_trajectory.json", ""))
        tg = td.get("task_graph")
        if not isinstance(tg, dict) or not tg.get("steps"):
            continue

        total_clips += 1
        in_ok = bool((td.get("input_validation") or {}).get("passed", True))
        y_ok = (td.get("yield_audit") or {}).get("status") == "CERTIFIED"
        is_certified = in_ok and y_ok
        if is_certified:
            certified_clips += 1

        recipes.append({
            "clip_id": cid,
            "certified": is_certified,
            "recipe_title": tg.get("recipe_title") or cid,
            "domain": tg.get("domain") or "general",
            "summary": tg.get("summary") or "",
            "workpiece": td.get("workpiece_name") or "Workpiece",
            "objects": tg.get("objects") or [],
            "num_steps": len(tg.get("steps") or []),
            "skill_sequence": tg.get("skill_sequence") or [],
            "provider": tg.get("provider") or "physics_state_machine",
        })

        for st in (tg.get("steps") or []):
            skill = str(st.get("skill") or "manipulate_generic")
            total_instances += 1
            entry = skills_index.get(skill)
            if entry is None:
                cat, desc = CANONICAL_SKILLS.get(skill, ("contact", "Manipulation primitive"))
                entry = {
                    "skill": skill,
                    "category": SKILL_CATEGORIES.get(skill, cat),
                    "description": desc,
                    "instance_count": 0,
                    "certified_instance_count": 0,
                    "total_duration_sec": 0.0,
                    "avg_duration_sec": 0.0,
                    "objects_seen": [],
                    "tools_seen": [],
                    "grasp_types": [],
                    "examples": [],
                }
                skills_index[skill] = entry

            dur = max(0.0, float(st.get("t_end", 0.0)) - float(st.get("t_start", 0.0)))
            entry["instance_count"] += 1
            if is_certified:
                entry["certified_instance_count"] += 1
            entry["total_duration_sec"] = round(entry["total_duration_sec"] + dur, 2)
            entry["avg_duration_sec"] = round(entry["total_duration_sec"] / entry["instance_count"], 2)

            target_obj = str(st.get("target_object") or "").strip()
            if target_obj and target_obj not in entry["objects_seen"]:
                entry["objects_seen"].append(target_obj)
            tool = str(st.get("tool") or "").strip()
            if tool and tool.lower() != "none" and tool not in entry["tools_seen"]:
                entry["tools_seen"].append(tool)
            grasp = str(st.get("grasp_type") or "").strip()
            if grasp and grasp.lower() != "none" and grasp not in entry["grasp_types"]:
                entry["grasp_types"].append(grasp)

            entry["examples"].append({
                "clip_id": cid,
                "certified": is_certified,
                "step_idx": int(st.get("step_idx", 0)),
                "frame_start": int(st.get("frame_start", 0)),
                "frame_end": int(st.get("frame_end", 0)),
                "t_start": float(st.get("t_start", 0.0)),
                "t_end": float(st.get("t_end", 0.0)),
                "time_range": str(st.get("time_range") or ""),
                "name": str(st.get("name") or ""),
                "hands": str(st.get("hands") or "NONE"),
                "tool": tool or "none",
                "target_object": target_obj,
                "precondition": str(st.get("precondition") or ""),
                "postcondition": str(st.get("postcondition") or ""),
                "grasp_type": grasp or "none",
            })

    # Sort skills by certified count then total count descending
    sorted_skills = dict(
        sorted(
            skills_index.items(),
            key=lambda kv: (-kv[1]["certified_instance_count"], -kv[1]["instance_count"], kv[0]),
        )
    )

    catalog = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_clips": total_clips,
        "certified_clips": certified_clips,
        "total_gesture_instances": total_instances,
        "unique_skills": len(sorted_skills),
        "skills": sorted_skills,
        "recipes": recipes,
    }

    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as wf:
            json.dump(catalog, wf, indent=2)
    return catalog


def load_skill_library_catalog(path: str = DEFAULT_SKILL_LIBRARY_PATH) -> Dict[str, Any]:
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "schema_version": "1.0",
        "total_clips": 0,
        "certified_clips": 0,
        "total_gesture_instances": 0,
        "unique_skills": 0,
        "skills": {},
        "recipes": [],
    }
