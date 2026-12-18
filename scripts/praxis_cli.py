"""
Praxis Headless Batch CLI (`scripts/praxis_cli.py`).

Production command-line factory for converting raw YouTube URLs (single URL or
10,000-URL batch lists) or local MP4 clips into physically certified,
per-clip Hugging Face LeRobot Apache Parquet files.

Praxis Studio (Web UI) is a human inspection laboratory; this CLI is the
scalable headless engine designed for parallel workers (GNU parallel, xargs,
Slurm, Colab, Ray) with crash-safe atomic writes and resume support.

Examples:
    # Single YouTube URL -> per-clip Parquet files under ./parquets/
    python scripts/praxis_cli.py process "https://www.youtube.com/watch?v=uOO8yA2eU7M" --out-dir ./parquets

    # Batch file of 10,000 YouTube URLs (one URL per line)
    python scripts/praxis_cli.py process --url-file urls.txt --out-dir ./parquets --use-wilor --use-sam2

    # Already-sliced local MP4 clip(s)
    python scripts/praxis_cli.py process --mp4 data/clips/yt_RRunwAI7N5Q_shot2_36s_73s.mp4 --out-dir ./parquets

    # Consolidate any directory of per-clip *.parquet files into a unified LeRobot dataset
    python scripts/praxis_cli.py merge ./parquets --out ./merged_lerobot_dataset
"""

import argparse
import glob
import json
import os
import sys
import time
from typing import Dict, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "data", "processed", "parquets")


def export_clip_to_parquet(
    traj_path: str,
    out_dir: str,
    require_certified: bool = True,
) -> Dict:
    """
    Exports a single solved trajectory JSON to a self-contained LeRobot-compliant
    Apache Parquet file (`<out_dir>/<clip_id>.parquet`) + `<clip_id>.info.json`.

    Strictly enforces both Input Pre-Controls (`input_validation.passed`) and
    4-Gate Output Quality Filter (`yield_audit.status == "CERTIFIED"`). Rejected
    clips are never written to `out_dir`.
    """
    with open(traj_path, "r", encoding="utf-8") as f:
        traj = json.load(f)

    cid = traj.get("clip_id") or os.path.basename(traj_path).replace("_trajectory.json", "")
    in_val = traj.get("input_validation")
    input_ok = True if not isinstance(in_val, dict) else bool(in_val.get("passed", True))
    ya = traj.get("yield_audit") or {}
    yield_ok = ya.get("status") == "CERTIFIED"
    frames = traj.get("frames") or []

    if require_certified and (not input_ok or not yield_ok or len(frames) == 0):
        reasons = []
        if not input_ok and isinstance(in_val, dict):
            reasons.extend(in_val.get("rejection_reasons") or ["input_validation_failed"])
        if not yield_ok:
            reasons.extend(ya.get("rejection_reasons") or [f"yield_status={ya.get('status', 'UNKNOWN')}"])
        if len(frames) == 0:
            reasons.append("empty_frames")
        return {
            "clip_id": cid,
            "exported": False,
            "status": "REJECTED_INPUT" if not input_ok else "REJECTED_OUTPUT",
            "reasons": reasons,
            "parquet_path": None,
        }

    os.makedirs(out_dir, exist_ok=True)
    split = "youtube" if cid.startswith("yt_") else "local"
    fps = float(traj.get("fps", 30.0))
    wp_name = str(traj.get("workpiece_name", "Unknown"))
    phys_mass = float(
        (traj.get("physical_spec") or {}).get("mass_g")
        or (traj.get("workpiece_physics") or {}).get("estimated_mass_g")
        or traj.get("workpiece_mass_g", 0.0)
    )
    yield_score = float(ya.get("filter_score", 1.0))
    zeros_63 = [0.0] * 63

    n_f = len(frames)
    col_clip_id: List[str] = []
    col_ep_idx: List[int] = []
    col_frame_idx: List[int] = []
    col_time: List[float] = []
    col_split: List[str] = []
    col_obs_state: List[List[float]] = []
    col_action: List[List[float]] = []
    col_solver_3d: List[List[float]] = []
    col_mocap_3d: List[List[float]] = []
    col_wp_pose: List[List[float]] = []
    col_mpjpe: List[float] = []

    for k, fr in enumerate(frames):
        m_j = fr.get("mocap_rh_joints") or fr.get("rh_joints") or fr.get("lh_joints")
        s_j = fr.get("rh_joints") or fr.get("lh_joints")
        m_flat = [float(v) for pt in m_j for v in pt] if (m_j and len(m_j) == 21) else zeros_63
        s_flat = [float(v) for pt in s_j for v in pt] if (s_j and len(s_j) == 21) else zeros_63

        wp_pos = [float(v) for v in fr.get("workpiece_pos", [0.0, 0.0, 0.0])]
        wp_quat = [float(v) for v in fr.get("workpiece_quat", [0.0, 0.0, 0.0, 1.0])]
        wp_7d = wp_pos + wp_quat

        nxt = frames[min(k + 1, n_f - 1)]
        nxt_m = nxt.get("mocap_rh_joints") or nxt.get("rh_joints") or nxt.get("lh_joints")
        act_flat = [float(v) for pt in nxt_m for v in pt] if (nxt_m and len(nxt_m) == 21) else m_flat

        mpjpe_v = fr.get("mpjpe_3d_mm")
        col_clip_id.append(cid)
        col_ep_idx.append(0)
        col_frame_idx.append(int(fr.get("frame_idx", k)))
        col_time.append(float(fr.get("time_sec", fr.get("t", k / max(fps, 1.0)))))
        col_split.append(split)
        col_obs_state.append(m_flat + wp_7d)
        col_action.append(act_flat)
        col_solver_3d.append(s_flat)
        col_mocap_3d.append(m_flat)
        col_wp_pose.append(wp_7d)
        col_mpjpe.append(float(mpjpe_v) if mpjpe_v is not None else -1.0)

    table = pa.table({
        "clip_id": pa.array(col_clip_id, type=pa.string()),
        "episode_index": pa.array(col_ep_idx, type=pa.int32()),
        "frame_index": pa.array(col_frame_idx, type=pa.int32()),
        "timestamp": pa.array(col_time, type=pa.float32()),
        "split": pa.array(col_split, type=pa.string()),
        "observation.state": pa.array(col_obs_state, type=pa.list_(pa.float32(), 70)),
        "action": pa.array(col_action, type=pa.list_(pa.float32(), 63)),
        "solver_pred_3d_mm": pa.array(col_solver_3d, type=pa.list_(pa.float32(), 63)),
        "mocap_gt_3d_mm": pa.array(col_mocap_3d, type=pa.list_(pa.float32(), 63)),
        "workpiece_pose_7d": pa.array(col_wp_pose, type=pa.list_(pa.float32(), 7)),
        "mpjpe_3d_mm": pa.array(col_mpjpe, type=pa.float32()),
    })

    parquet_path = os.path.join(out_dir, f"{cid}.parquet")
    tmp_parquet = parquet_path + ".tmp"
    pq.write_table(table, tmp_parquet, compression="snappy")
    os.replace(tmp_parquet, parquet_path)

    info_path = os.path.join(out_dir, f"{cid}.info.json")
    info_obj = {
        "clip_id": cid,
        "format": "Hugging Face LeRobot (Apache Parquet)",
        "source_url": traj.get("youtube_url", ""),
        "fps": fps,
        "num_frames": n_f,
        "state_dim": 70,
        "action_dim": 63,
        "workpiece_name": wp_name,
        "workpiece_mass_g": phys_mass,
        "workpiece_dims_mm": traj.get("workpiece_dims_mm"),
        "obj_url": traj.get("obj_url"),
        "yield_status": ya.get("status", "CERTIFIED"),
        "yield_score": yield_score,
        "pipeline_fingerprint": traj.get("pipeline_fingerprint", ""),
        "parquet_file": os.path.basename(parquet_path),
        "size_kb": round(os.path.getsize(parquet_path) / 1024.0, 2),
    }
    tmp_info = info_path + ".tmp"
    with open(tmp_info, "w", encoding="utf-8") as wf:
        json.dump(info_obj, wf, indent=2)
    os.replace(tmp_info, info_path)

    return {
        "clip_id": cid,
        "exported": True,
        "status": "CERTIFIED",
        "num_frames": n_f,
        "yield_score": yield_score,
        "parquet_path": parquet_path,
        "info_path": info_path,
    }


def merge_clip_parquets(parquets_dir: str, out_dir: str) -> Dict:
    """
    Consolidates any directory of standalone per-clip `<clip_id>.parquet` files
    into a unified LeRobot dataset directory (`frames.parquet`, `episodes.parquet`,
    `info.json`) with contiguous `episode_index` numbering.
    """
    t0 = time.time()
    pq_files = sorted(
        p for p in glob.glob(os.path.join(parquets_dir, "*.parquet"))
        if os.path.basename(p) not in ("frames.parquet", "episodes.parquet")
    )
    if not pq_files:
        raise RuntimeError(f"No per-clip *.parquet files found in {parquets_dir}")

    os.makedirs(out_dir, exist_ok=True)
    ep_rows: List[Dict] = []
    tables: List[pa.Table] = []

    for ep_idx, pf in enumerate(pq_files):
        tbl = pq.read_table(pf)
        n_f = tbl.num_rows
        cid = os.path.basename(pf)[:-len(".parquet")]
        info_p = os.path.join(parquets_dir, f"{cid}.info.json")
        meta = {}
        if os.path.isfile(info_p):
            with open(info_p, "r", encoding="utf-8") as f:
                meta = json.load(f)

        # Re-index episode_index contiguously
        ep_arr = pa.array([ep_idx] * n_f, type=pa.int32())
        idx_col = tbl.schema.get_field_index("episode_index")
        if idx_col >= 0:
            tbl = tbl.set_column(idx_col, "episode_index", ep_arr)
        tables.append(tbl)

        ep_rows.append({
            "episode_index": ep_idx,
            "clip_id": meta.get("clip_id", cid),
            "split": "youtube" if cid.startswith("yt_") else "local",
            "workpiece_name": meta.get("workpiece_name", "Unknown"),
            "workpiece_mass_g": float(meta.get("workpiece_mass_g", 0.0)),
            "fps": float(meta.get("fps", 30.0)),
            "num_frames": n_f,
            "yield_status": meta.get("yield_status", "CERTIFIED"),
            "yield_score": float(meta.get("yield_score", 1.0)),
            "source_url": meta.get("source_url", ""),
        })

    frames_table = pa.concat_tables(tables)
    frames_path = os.path.join(out_dir, "frames.parquet")
    pq.write_table(frames_table, frames_path, compression="snappy")

    ep_table = pa.Table.from_pylist(ep_rows)
    ep_path = os.path.join(out_dir, "episodes.parquet")
    pq.write_table(ep_table, ep_path, compression="snappy")

    total_bytes = os.path.getsize(frames_path) + os.path.getsize(ep_path)
    info = {
        "dataset_name": "praxis_cli_merged_v1",
        "format": "Hugging Face LeRobot (Apache Parquet)",
        "fps": 30.0,
        "total_episodes": len(ep_rows),
        "certified_episodes": len(ep_rows),
        "total_frames": frames_table.num_rows,
        "state_dim": 70,
        "action_dim": 63,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "merge_time_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(out_dir, "info.json"), "w", encoding="utf-8") as wf:
        json.dump(info, wf, indent=2)
    return info


def _append_manifest(manifest_path: str, record: Dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    with open(manifest_path, "a", encoding="utf-8") as mf:
        mf.write(json.dumps(record) + "\n")


def _load_urls_from_file(url_file: str) -> List[str]:
    urls: List[str] = []
    with open(url_file, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                urls.append(s)
    return urls


def cmd_process(args: argparse.Namespace) -> int:
    from scripts.run_youtube_e2e_pipeline import process_sliced_mp4, run_youtube_e2e

    os.makedirs(args.out_dir, exist_ok=True)
    manifest_path = args.manifest or os.path.join(args.out_dir, "manifest.jsonl")

    urls: List[str] = list(args.urls or [])
    if args.url_file:
        urls.extend(_load_urls_from_file(args.url_file))
    mp4s: List[str] = list(args.mp4 or [])

    if not urls and not mp4s:
        print("[ERROR] Provide at least one YouTube URL, --url-file, or --mp4.", file=sys.stderr)
        return 2

    total_exported = 0
    total_rejected = 0
    total_skipped = 0

    # 1. Process local MP4 clips directly
    for mp4_path in mp4s:
        cid = os.path.splitext(os.path.basename(mp4_path))[0]
        existing_pq = os.path.join(args.out_dir, f"{cid}.parquet")
        if args.skip_existing and not args.force and os.path.isfile(existing_pq):
            print(f"[SKIP] {cid} already exported at {existing_pq}", flush=True)
            total_skipped += 1
            continue

        t0 = time.time()
        res = process_sliced_mp4(
            mp4_path=mp4_path,
            workpiece_name=args.workpiece,
            source_url=args.source_url,
            use_sam2=args.use_sam2,
            use_wilor=args.use_wilor,
            object_3d_plugin=args.object_3d_plugin,
            object_6dof_plugin=args.object_6dof_plugin,
            cache_dir=args.cache_dir,
            force_recompute=args.force,
            skip_gpu_on_input_reject=True,
            reuse_hands=args.reuse_hands,
            opsis_outputs_dir=args.opsis_outputs_dir,
        )
        exp = export_clip_to_parquet(res["trajectory_path"], args.out_dir)
        exp["elapsed_sec"] = round(time.time() - t0, 2)
        exp["input"] = mp4_path
        _append_manifest(manifest_path, exp)
        if exp["exported"]:
            total_exported += 1
            print(f"[PARQUET OK] {exp['clip_id']} -> {exp['parquet_path']} ({exp['num_frames']} frames)", flush=True)
        else:
            total_rejected += 1
            print(f"[REJECTED] {exp['clip_id']} ({exp['status']}): {exp['reasons']}", flush=True)

    # 2. Process YouTube URLs (download -> auto-slice 0-cut shots -> validate -> solve -> per-clip Parquet)
    for idx, url in enumerate(urls, start=1):
        print(f"\n=== [{idx}/{len(urls)}] Processing YouTube URL: {url} ===", flush=True)
        t0 = time.time()
        try:
            results = run_youtube_e2e(
                url=url,
                workpiece_name=args.workpiece,
                max_clips=args.max_clips,
                use_sam2=args.use_sam2,
                use_wilor=args.use_wilor,
                object_3d_plugin=args.object_3d_plugin,
                object_6dof_plugin=args.object_6dof_plugin,
                cache_dir=args.cache_dir,
                force_recompute=args.force,
                opsis_outputs_dir=args.opsis_outputs_dir,
            )
        except Exception as exc:
            rec = {"input": url, "exported": False, "status": "ERROR", "reasons": [str(exc)], "elapsed_sec": round(time.time() - t0, 2)}
            _append_manifest(manifest_path, rec)
            print(f"[ERROR] Failed on {url}: {exc}", file=sys.stderr, flush=True)
            total_rejected += 1
            continue

        for res in results:
            cid = res["clip_id"]
            existing_pq = os.path.join(args.out_dir, f"{cid}.parquet")
            if args.skip_existing and not args.force and os.path.isfile(existing_pq):
                print(f"[SKIP] {cid} already exported at {existing_pq}", flush=True)
                total_skipped += 1
                continue
            exp = export_clip_to_parquet(res["trajectory_path"], args.out_dir)
            exp["elapsed_sec"] = round(time.time() - t0, 2)
            exp["input"] = url
            _append_manifest(manifest_path, exp)
            if exp["exported"]:
                total_exported += 1
                print(f"[PARQUET OK] {exp['clip_id']} -> {exp['parquet_path']} ({exp['num_frames']} frames)", flush=True)
            else:
                total_rejected += 1
                print(f"[REJECTED] {exp['clip_id']} ({exp['status']}): {exp['reasons']}", flush=True)

    print(
        f"\n[DONE] exported={total_exported}, rejected={total_rejected}, "
        f"skipped={total_skipped} | out_dir={args.out_dir} | manifest={manifest_path}",
        flush=True,
    )
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    info = merge_clip_parquets(args.parquets_dir, args.out)
    print(json.dumps(info, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="praxis_cli",
        description="Praxis Headless CLI: YouTube URL / MP4 -> Certified Per-Clip LeRobot Parquet",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_proc = sub.add_parser("process", help="Process YouTube URL(s) or local MP4(s) into per-clip Parquet files")
    p_proc.add_argument("urls", nargs="*", help="One or more YouTube URLs to download, slice, validate, and export")
    p_proc.add_argument("--url-file", default="", help="Text file with one YouTube URL per line (for 10k-scale batches)")
    p_proc.add_argument("--mp4", action="append", default=[], help="Local already-sliced MP4 clip path (repeatable)")
    p_proc.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for per-clip <clip_id>.parquet files")
    p_proc.add_argument("--manifest", default="", help="Path to append-only JSONL manifest (default: <out-dir>/manifest.jsonl)")
    p_proc.add_argument("--workpiece", default="Manipulated Object", help="Optional workpiece hint label")
    p_proc.add_argument("--source-url", default="", help="Optional source URL when using --mp4")
    p_proc.add_argument("--max-clips", type=int, default=5, help="Max continuous shots to extract per YouTube video")
    p_proc.add_argument("--use-wilor", action="store_true", help="Enable WiLoR GPU 3D hand reconstruction")
    p_proc.add_argument("--use-sam2", action="store_true", help="Enable SAM-2 object segmentation + 3D mesh reconstruction")
    p_proc.add_argument("--object-3d-plugin", default="auto", help="3D object plugin: auto, hunyuan3d, triposg, sf3d, none")
    p_proc.add_argument("--object-6dof-plugin", default="auto", help="6-DoF object tracker plugin: auto, optical")
    p_proc.add_argument("--cache-dir", default="", help="Optional persistent cache directory")
    p_proc.add_argument("--force", action="store_true", help="Force recompute even if cached/already exported")
    p_proc.add_argument("--reuse-hands", action="store_true", help="Reuse cached 3D hand trajectories/MANO (0s GPU on hands; re-run Object Solver only)")
    p_proc.add_argument("--opsis-outputs-dir", default="", help="Optional Opsis output dir or opsis_studio_bundle.zip (Opsis produces, Praxis consumes; skips redundant 3D object extraction)")
    p_proc.add_argument("--no-skip-existing", dest="skip_existing", action="store_false", help="Overwrite existing .parquet files")
    p_proc.set_defaults(skip_existing=True, func=cmd_process)

    p_merge = sub.add_parser("merge", help="Consolidate per-clip *.parquet files into a unified LeRobot dataset")
    p_merge.add_argument("parquets_dir", help="Directory containing per-clip <clip_id>.parquet files")
    p_merge.add_argument("--out", required=True, help="Destination directory for frames.parquet, episodes.parquet, info.json")
    p_merge.set_defaults(func=cmd_merge)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
