"""Unit tests for the headless batch CLI (`scripts/praxis_cli.py`)."""

import json
import os
import pyarrow.parquet as pq

from scripts.praxis_cli import export_clip_to_parquet, merge_clip_parquets


def _make_traj(clip_id: str, input_passed: bool = True, yield_status: str = "CERTIFIED", n_frames: int = 5):
    joints = [[float(i), float(i * 2), 480.0] for i in range(21)]
    frames = [
        {
            "t": round(k / 30.0, 4),
            "rh_joints": joints,
            "lh_joints": joints,
            "workpiece_pos": [0.0, 0.0, 490.0],
            "workpiece_quat": [0.0, 0.0, 0.0, 1.0],
        }
        for k in range(n_frames)
    ]
    return {
        "clip_id": clip_id,
        "fps": 30.0,
        "youtube_url": f"https://www.youtube.com/watch?v={clip_id}",
        "workpiece_name": "Master Lock No. 3",
        "workpiece_physics": {"estimated_mass_g": 195.0},
        "input_validation": {
            "status": "PASSED" if input_passed else "REJECTED",
            "passed": input_passed,
            "rejection_reasons": [] if input_passed else ["continuous_shot(1 cuts)"],
        },
        "yield_audit": {
            "status": yield_status,
            "filter_score": 0.98 if yield_status == "CERTIFIED" else 0.0,
            "rejection_reasons": [] if yield_status == "CERTIFIED" else ["sdf_penetration_exceeded"],
        },
        "frames": frames,
    }


def test_export_clip_to_parquet_certified_and_rejected(tmp_path):
    out_dir = tmp_path / "parquets"

    # 1. Certified clip exports cleanly
    ok_traj = tmp_path / "yt_ok_shot1_trajectory.json"
    ok_traj.write_text(json.dumps(_make_traj("yt_ok_shot1", True, "CERTIFIED", 6)), encoding="utf-8")
    res_ok = export_clip_to_parquet(str(ok_traj), str(out_dir))
    assert res_ok["exported"] is True
    assert res_ok["num_frames"] == 6
    assert os.path.isfile(res_ok["parquet_path"])
    assert os.path.isfile(res_ok["info_path"])

    tbl = pq.read_table(res_ok["parquet_path"])
    assert tbl.num_rows == 6
    assert len(tbl["observation.state"][0].as_py()) == 70
    assert len(tbl["action"][0].as_py()) == 63

    # 2. Input-rejected clip is never written to out_dir
    bad_in = tmp_path / "yt_bad_in_trajectory.json"
    bad_in.write_text(json.dumps(_make_traj("yt_bad_in", False, "CERTIFIED", 6)), encoding="utf-8")
    res_in = export_clip_to_parquet(str(bad_in), str(out_dir))
    assert res_in["exported"] is False
    assert res_in["status"] == "REJECTED_INPUT"
    assert not os.path.exists(out_dir / "yt_bad_in.parquet")

    # 3. Output-rejected clip is never written to out_dir
    bad_out = tmp_path / "yt_bad_out_trajectory.json"
    bad_out.write_text(json.dumps(_make_traj("yt_bad_out", True, "REJECTED", 6)), encoding="utf-8")
    res_out = export_clip_to_parquet(str(bad_out), str(out_dir))
    assert res_out["exported"] is False
    assert res_out["status"] == "REJECTED_OUTPUT"
    assert not os.path.exists(out_dir / "yt_bad_out.parquet")


def test_merge_clip_parquets(tmp_path):
    pq_dir = tmp_path / "parquets"
    for cid, nf in [("yt_clipA_shot1", 4), ("yt_clipB_shot2", 7)]:
        tp = tmp_path / f"{cid}_trajectory.json"
        tp.write_text(json.dumps(_make_traj(cid, True, "CERTIFIED", nf)), encoding="utf-8")
        res = export_clip_to_parquet(str(tp), str(pq_dir))
        assert res["exported"] is True

    merged_dir = tmp_path / "merged"
    info = merge_clip_parquets(str(pq_dir), str(merged_dir))
    assert info["total_episodes"] == 2
    assert info["total_frames"] == 11

    frames_tbl = pq.read_table(str(merged_dir / "frames.parquet"))
    ep_indices = frames_tbl["episode_index"].to_pylist()
    assert ep_indices == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
    ep_tbl = pq.read_table(str(merged_dir / "episodes.parquet"))
    assert ep_tbl.num_rows == 2
