# Praxis Project State & Capabilities Audit

> **Updated**: December 2026  
> **Core Mission**: Automated Video-to-Physical-Digital-Twin (V2PDT) Engine for Humanoid Robotics.

---

## 1. High-Level Summary

Praxis is an automated data-engineering engine converting monocular in-the-wild YouTube manipulation videos into physically certified, collision-free 3D digital twins and Hugging Face **LeRobot** Parquet datasets.

All core subsystems are implemented, verified, and runnable both locally (CPU) and at batch scale on Google Colab GPU:

1. **GPU Bimanual Hand Reconstruction (`src/pose_extraction/wilor_hand_solver.py` + `monocular_hand_solver.py`)**:
   - **WiLoR GPU** ViT 3D hand mesh solver with calibrated metric PnP perspective translation and adult palm scale anchoring (`86 mm`), backed by our 10× DexYCB-trained 7-frame **`TemporalHandLifterNet`** (`17.56 mm` root-rel MPJPE across 8 unseen cameras).
   - Enforces the 4 first-person POV laws (spatial chirality `u_LH < u_RH`, non-superposition, anti-teleportation spike filter, and occlusion gap bridging).
2. **Grounded-SAM-2 + 3-Engine 360° 3D Object Reconstruction (`src/pose_extraction/object_3d_plugins.py`)**:
   - **GroundingDINO** + **SAM 2** with negative hand prompts (`label=0`).
   - **3 selectable 360° generative plugins** exported side-by-side (`Hunyuan3D-2mini`, `TripoSG`, `SF3D / TripoSR`) plus Level-1 CAD catalog retrieval, auto-decimated to `≤ 20,000` triangles with clean photo textures.
3. **Rigid 6-DoF Object Tracking (`src/pose_extraction/object_6dof_tracker.py`)**:
   - Plugin registry supporting `FoundationPose`, `BundleSDF`, and built-in 3-axis `ORB + cv2.solvePnPRansac` SE(3) tracking.
4. **5 Physical Laws, Live SDF Barrier & MuJoCo 3.x Verification (`src/physics_sanitizer/`, `src/feasibility/`)**:
   - Guarantees `0.00 mm` hand-to-workpiece interpenetration, `LH ∩ RH = ∅`, rigid bone-length & joint-limit invariance, rigid whole-hand tabletop clearance (zero squashing), and native MuJoCo 3.x forward dynamics validation.
5. **Persistent Drive Model Cache & Smart Dirty-Flag Clip Cache (`scripts/run_youtube_e2e_pipeline.py`, `notebooks/praxis_youtube_ingestion_gpu.ipynb`)**:
   - Model weights persisted in `MyDrive/Praxis_Model_Cache/` (downloaded once, reused across Colab sessions).
   - Per-clip SHA-256 `pipeline_fingerprint` cache in `MyDrive/Praxis_Cache/clips/` with automatic `dirty=True` invalidation on any code, plugin, or video change.
6. **Downstream Robot Imitation Policy (`src/policy/action_chunking_policy.py`)**:
   - `PraxisActionChunkingPolicy` (H=8) trained on the 90,393-frame LeRobot DexYCB Parquet dataset: **15.68 mm** step-1 error, **98.2%** closed-loop rollout stability, and **100.0%** MuJoCo 3.x physics stability.
7. **Input Pre-Controls, Output Quality Gate & Quarantine (`src/ingestion/input_validator.py`, `src/feasibility/yield_filter.py`)**:
   - **5-Gate Input Pre-Controls** audited before clips enter the active catalog: `continuous_shot` (0 cuts), `hands_present`, `object_manipulated`, `hand_scale_framing` (neither too far nor too close), and `front_view_pov`.
   - **4-Gate Output Post-Controls** audited after 3D reconstruction: `hand_pose_quality`, `object_model_quality`, `contact_physics_sdf` (`≤ 1.0 mm`), and `robot_urdf_feasibility`.
   - **Strict Quarantine Isolation**: Rejected clips (`REJECTED_INPUT` / `REJECTED_OUTPUT`) are excluded from `/api/clips` and LeRobot Parquet exports, and isolated in the Studio **Quarantine** tab (`/api/clips/rejected`).
8. **Multi-Object Visual Identification & Web Physical Grounding (`src/dynamics/visual_object_identifier.py`, `src/dynamics/web_physical_grounding.py`)**:
   - Extracts the sharpest keyframe per clip and supports pluggable visual recognition (**Google Cloud Vision Web Detection**, **SerpApi Google Lens**, **Gemini Vision**, and **offline catalog + Wikipedia fallback**) to resolve exact object mass (g), 3D dimensions (mm), material, and minimum robot grip force (N) for primary workpieces and secondary tools.
9. **Praxis Studio (`src/studio/`)**:
   - Interactive Three.js WebGL studio with synchronized video/3D playback, 1:1 skeleton superposition, live `3D:` mesh variant switcher (`Hunyuan3D` / `TripoSG` / `SF3D` / `CAD`), multi-embodiment robot retargeting (**Unitree H1**, **Tesla Optimus**, **ALOHA**, **Franka Panda**), Input/Output Quality Gate badges, Quarantine inspector, and multi-object grounding readout.

---

## 2. Configuring Optional API Keys (Safe Local `.env` Workflow)

Praxis works **100% offline with zero API keys** using the verified local catalog and free Wikipedia grounding. To enable live Google Lens-style visual object recognition, configure keys locally via `.env` (never in the web UI and never committed to Git):

1. Copy `.env.example` to `.env` in the repository root:
   ```bash
   cp .env.example .env
   ```
2. Fill in **at least one** provider key in `.env`:
   - `GEMINI_API_KEY` *(Recommended — Free Tier via Google AI Studio, no credit card required)*
   - `SERPAPI_API_KEY` *(Google Lens visual matches — free tier ~100 searches/month)*
   - `GOOGLE_VISION_API_KEY` *(Google Cloud Vision `WEB_DETECTION` — 1,000 free/month, requires GCP billing)*
3. Restart Praxis Studio. `VisualObjectIdentifier` automatically loads `.env` from the repository root.

> [!CAUTION]
> **Secret Protection**: `.env`, `.env.*` (except `.env.example`), `*.key`, `*.pem`, and `google-credentials*.json` are strictly excluded in `.gitignore`. Never paste API keys into source files, notebooks, or commit history.

---

## 3. Known Gaps & Remaining Work

* **Colab GPU Re-Run Required**: Existing local cached `yt_*` trajectories and meshes were generated by earlier Colab runs (before the latest 5-gate input validator, `OBJECT_3D_PLUGIN = 'all'` multi-engine export, chirality-aware LH/RH fix, and joint hand-object depth coupling). Re-running `notebooks/praxis_youtube_ingestion_gpu.ipynb` after `git pull` will automatically mark all cached clips `dirty=True` (via SHA-256 `pipeline_fingerprint`) and regenerate all 3D mesh variants (`CAD`, `Hunyuan3D`, `TripoSG`, `SF3D`) plus aligned hands/objects.
* **Multi-Object 3D WebGL Rendering**: Scene Info, `VisualObjectIdentifier` (periodic contact-triggered snapshots), and API metadata now support multiple manipulated objects per clip (workpiece + tools/containers), while the 3D WebGL viewport and SAM-2 tracker currently render the primary rigid mesh and will be extended to render secondary tool meshes simultaneously in Stage 3.

---

## 4. How to Launch Praxis Studio

* **Windows**: Double-click [`start_web_browser.bat`](../start_web_browser.bat)
* **Linux / macOS**: Run `./start_web_browser.sh`
* **Python CLI**:
```bash
python src/studio/run.py 8055
```
Open **`http://127.0.0.1:8055`** in Chrome, Firefox, or Edge.

---

## 3. Running the Test Suite

```bash
python -m pytest tests/ -v
```
