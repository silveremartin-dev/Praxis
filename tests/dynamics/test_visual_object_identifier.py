"""Unit tests for Google Lens-style Visual Object Identification (`src/dynamics/visual_object_identifier.py`)."""

from unittest.mock import patch

import cv2
import numpy as np

from src.dynamics.visual_object_identifier import VisualObjectIdentifier, VisualObjectMatch


def _write_test_clip(path: str, n_frames: int = 15):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, 15.0, (320, 180))
    for i in range(n_frames):
        fr = np.full((180, 320, 3), (40, 40, 40), dtype=np.uint8)
        cv2.rectangle(fr, (110, 50), (210, 140), (200, 200, 200), 2)
        cv2.putText(fr, f"OBJ {i}", (125, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(fr)
    writer.release()


def test_visual_identifier_extracts_keyframe_and_grounds_offline(tmp_path):
    mp4 = str(tmp_path / "sample_lock.mp4")
    _write_test_clip(mp4)

    identifier = VisualObjectIdentifier(google_vision_api_key="", gemini_api_key="", serpapi_api_key="")
    res = identifier.identify_and_ground(
        mp4,
        hint_label="Master Lock No. 3",
        secondary_hints=["screwdriver"],
        allow_web_lookup=False,
    )

    assert res["visual_match"]["provider"] == "catalog_fallback"
    assert res["physical_spec"]["mass_g"] == 195.0
    assert res["physical_spec"]["dims_mm"] == [40.0, 22.0, 50.0]
    assert res["physical_spec"]["min_grip_force_n"] > 0.0
    assert len(res["objects"]) == 2
    assert res["objects"][0]["role"] == "workpiece"
    assert res["objects"][1]["role"] == "tool"
    assert res["objects"][1]["physical_spec"]["mass_g"] == 215.0


def test_visual_identifier_uses_google_lens_web_detection_when_available(tmp_path):
    mp4 = str(tmp_path / "sample_controller.mp4")
    _write_test_clip(mp4)

    mock_match = VisualObjectMatch(
        identified_name="Sony PS5 DualSense Controller",
        provider="google_vision_web_detection",
        confidence=0.93,
        candidates=["Sony PS5 DualSense Controller", "PlayStation 5 Controller"],
        keyframe_index=7,
    )
    identifier = VisualObjectIdentifier(google_vision_api_key="dummy-key")
    with patch.object(identifier, "_query_google_vision_web_detection", return_value=mock_match):
        res = identifier.identify_and_ground(mp4, hint_label="unknown_clip", allow_web_lookup=False)

    assert res["visual_match"]["provider"] == "google_vision_web_detection"
    assert res["visual_match"]["identified_name"] == "Sony PS5 DualSense Controller"
    assert res["physical_spec"]["mass_g"] == 280.0
    assert res["physical_spec"]["dims_mm"] == [160.0, 66.0, 106.0]
