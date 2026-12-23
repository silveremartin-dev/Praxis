"""
Batch Semantic Task Graph & Skill Library Builder (`scripts/extract_skill_library.py`).

Runs `extract_semantic_task_graph` on all Praxis YouTube clips, writes `task_graph`,
`phases`, `movement_sense`, `pre_condition`, `post_condition`, and `vla_prompt`
directly into each clip's trajectory & scene metadata JSON, and compiles the
global Manipulation Skill Library (`data/skill_library/catalog.json`).

Usage:
    python scripts/extract_skill_library.py
    python scripts/extract_skill_library.py --no-gemini
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.semantics.skill_library import DEFAULT_SKILL_LIBRARY_PATH, build_skill_library_catalog
from src.semantics.task_graph_extractor import extract_semantic_task_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract semantic task graphs and build Praxis Skill Library.")
    parser.add_argument("--no-gemini", action="store_true", help="Use deterministic physics segmentation only (offline).")
    parser.add_argument("--clip", default="", help="Optional single clip_id to process.")
    args = parser.parse_args()

    processed_dir = os.path.join(REPO_ROOT, "data", "processed")
    clips_dir = os.path.join(REPO_ROOT, "data", "clips")
    pattern = f"{args.clip}_trajectory.json" if args.clip else "yt_*_trajectory.json"
    traj_files = sorted(glob.glob(os.path.join(processed_dir, pattern)))

    for tp in traj_files:
        cid = os.path.basename(tp).replace("_trajectory.json", "")
        with open(tp, "r", encoding="utf-8") as f:
            td = json.load(f)
        if not (td.get("frames") or []):
            continue

        mp4 = os.path.join(clips_dir, f"{cid}.mp4")
        tg = extract_semantic_task_graph(
            td,
            video_path=mp4 if os.path.isfile(mp4) else "",
            use_gemini=not args.no_gemini,
        )
        td["task_graph"] = tg
        td["phases"] = tg.get("steps") or []
        tmp_tp = tp + ".tmp"
        with open(tmp_tp, "w", encoding="utf-8") as wf:
            json.dump(td, wf)
        os.replace(tmp_tp, tp)

        meta_path = os.path.join(clips_dir, f"{cid}.json")
        if os.path.isfile(meta_path):
            with open(meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)
            meta["task_graph"] = tg
            meta["phases"] = tg.get("steps") or []
            meta["movement_sense"] = tg.get("movement_sense") or ""
            meta["pre_condition"] = tg.get("pre_condition") or ""
            meta["post_condition"] = tg.get("post_condition") or ""
            meta["vla_prompt"] = tg.get("vla_prompt") or ""
            meta["action_verb"] = tg.get("recipe_title") or meta.get("action_verb", "")
            with open(meta_path, "w", encoding="utf-8") as mf:
                json.dump(meta, mf, indent=2)

        print(
            f"[OK] {cid:32s} | {tg['provider']:28s} | {tg['domain']:16s} | "
            f"{tg['num_steps']} steps | {tg['recipe_title']} | {tg['skill_sequence']}",
            flush=True,
        )

    catalog = build_skill_library_catalog(
        processed_dir=processed_dir,
        clips_dir=clips_dir,
        out_path=DEFAULT_SKILL_LIBRARY_PATH,
    )
    print(
        f"\n[SKILL LIBRARY] {catalog['unique_skills']} unique canonical skills across "
        f"{catalog['total_gesture_instances']} gesture instances "
        f"({catalog['certified_clips']}/{catalog['total_clips']} certified clips) -> {DEFAULT_SKILL_LIBRARY_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
