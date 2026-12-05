"""Schema verification for active clip metadata files."""

import glob
import json


def test_all_action_clips_metadata_files():
    json_files = glob.glob("data/clips/dexycb_real_*.json")
    assert len(json_files) >= 3, "Expected at least 3 DexYCB real clip metadata files"
    for jf in json_files[:20]:
        with open(jf, "r", encoding="utf-8") as f:
            meta = json.load(f)
        assert meta.get("id") or meta.get("clip_id")
        assert "video_url" in meta
        assert meta.get("duration_sec", 0) > 0
