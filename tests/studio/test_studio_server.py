"""
Unit tests for Praxis Studio FastAPI backend (`tests/studio/test_studio_server.py`).
Verifies:
1. Static web page serving (index.html, strictly English UI).
2. Dynamic DexYCB clips catalog and train/test split labeling.
3. Hardware robot specifications (Unitree H1, Tesla Optimus, ALOHA, Franka).
4. Native MuJoCo forward dynamics simulation on YCB scenes.
"""

from fastapi.testclient import TestClient
from src.studio.server import app

client = TestClient(app)


def test_get_index_html():
    """Verify root endpoint serves the English Praxis Studio SPA."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    assert "PRAXIS STUDIO" in response.text
    assert "VISION SOLVER" in response.text


def test_get_clips_catalog():
    """Verify dynamic clips catalog endpoint returns valid clip list."""
    response = client.get("/api/clips")
    assert response.status_code == 200
    clips = response.json()
    assert isinstance(clips, list)
    if clips:
        first = clips[0]
        assert "id" in first
        assert "video_url" in first
        assert "split" in first


def test_get_clip_not_found():
    """Verify 404 response for unknown clip identifier."""
    response = client.get("/api/clip/non_existent_clip_123")
    assert response.status_code == 404


def test_get_robots_list():
    """Verify list of supported robot embodiments."""
    response = client.get("/api/robots")
    assert response.status_code == 200
    robots = response.json()
    assert len(robots) >= 4
    ids = [r["id"] for r in robots]
    assert "unitree_h1" in ids
    assert "tesla_optimus" in ids
    assert "aloha_viperx" in ids
    assert "franka_panda" in ids


def test_get_unitree_h1_specs():
    """Verify hardware parameters for Unitree H1 Inspire DexHand."""
    response = client.get("/api/robot/unitree_h1")
    assert response.status_code == 200
    data = response.json()
    assert data["active_dof"] == 6
    assert data["total_joints"] == 12
    assert len(data["fingers"]) == 5


def test_get_unknown_robot():
    """Verify 404 response for unknown robot identifier."""
    response = client.get("/api/robot/unknown_robot_xyz")
    assert response.status_code == 404


def test_mujoco_simulate_dexycb_bowl():
    """Verify native MuJoCo forward dynamics stepping on a DexYCB scene."""
    response = client.post(
        "/api/mujoco/simulate",
        json={"scene_id": "dexycb_real_20200709_150906", "duration_sec": 0.3, "impulse_n": 0.0},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["is_dynamically_stable"] is True
    assert data["total_frames"] > 0
    assert data["numerical_explosion_detected"] is False


def test_quality_gate_and_rejected_quarantine_endpoints():
    """Verify active clips carry quality_gate_status + badges and quarantine endpoint returns rejected clips."""
    res_active = client.get("/api/clips")
    assert res_active.status_code == 200
    active = res_active.json()
    for c in active:
        assert c.get("quality_gate_status") == "CERTIFIED"

    res_rej = client.get("/api/clips/rejected")
    assert res_rej.status_code == 200
    rejected = res_rej.json()
    assert isinstance(rejected, list)
    for c in rejected:
        assert c.get("quality_gate_status") in ("REJECTED_INPUT", "REJECTED_OUTPUT")


def test_visual_object_identify_endpoint():
    """Verify Google Lens-style Visual Object ID & Web Grounding API on an active clip."""
    clips = client.get("/api/clips").json()
    assert len(clips) > 0
    cid = clips[0]["id"]
    res = client.post(f"/api/clip/{cid}/identify-object", json={"allow_web_lookup": False})
    assert res.status_code == 200
    payload = res.json()
    assert payload["clip_id"] == cid
    assert "visual_match" in payload
    assert "physical_spec" in payload
    assert payload["physical_spec"]["mass_g"] > 0
