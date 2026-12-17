# Praxis Project State & Technical Roadmap

> **Updated**: December 2026  
> **Core Mission**: Automated Video-to-Physical-Digital-Twin (V2PDT) engine converting monocular in-the-wild web videos (YouTube) into collision-free, contact-certified 3D trajectories and Hugging Face **LeRobot** Parquet datasets for humanoid robot manipulation.

*(This document merges the former `PROJECT_STATE.md` and `ROADMAP.md` into a single source of truth.)*

---

## 1. Current Project Status (What Is Implemented & Verified Today)

| Subsystem | Status | Verified Capabilities & Metrics |
| :--- | :---: | :--- |
| **Bimanual Hand Tracking (2D + 3D)** | **Production-ready (~90%)** | **WiLoR GPU** ViT 3D hand solver + 10× DexYCB-trained 7-frame **`TemporalHandLifterNet`** (`17.56 mm` root-rel MPJPE across 8 unseen cameras, `26.39 mm` abs median). Chirality-aware LH/RH tracking, rigid whole-hand SDF projection (`0.00 mm` bone stretching, `0.00 mm` penetration), bimanual 2D finger-touch depth coupling, and left-border 2D overlay support. |
| **Input & Output Quality Gates + Quarantine** | **Implemented (85%)** | **5-Gate Input Pre-Controls** (`continuous_shot`, `hands_present`, `object_manipulated`, `hand_scale_framing`, `front_view_pov`) + **4-Gate Output Post-Controls** (`hand_pose_quality`, `object_model_quality`, `contact_physics_sdf`, `robot_urdf_feasibility`). Rejected clips are strictly quarantined in `/api/clips/rejected` and excluded from `/api/clips` and LeRobot exports. |
| **Grasp-Coupled 6-DoF & Multi-Object Registry** | **Implemented (Active Tuning)** | `enforce_grasp_coupled_6dof` rigidly attaches held objects to the grasping hand's palm frame (`T_obj = T_hand * T_offset`, objects never fly untouched) under the invariant `<= 1 active object per hand`. `DynamicSceneObjectRegistry` tracks multi-object lifecycles (`t_appear`, `t_disappear`, `held_by`, `role`, `function`, `mass_g`, `dims_mm`, `min_grip_force_n`) with multi-object 3D rendering in Praxis Studio. |
| **Visual Object ID & Web Physical Grounding** | **Implemented (90%)** | **Florence-2 (`microsoft/Florence-2-base`) → Gemini Vision** multi-object pipeline (`florence2_detector.py` + `visual_object_identifier.py` + `scene_object_registry.py`): zero-shot periodic object detection on Colab GPU followed by Gemini Vision / Google Vision / SerpApi / Wikipedia grounding for exact model, weight (g), dims (mm), function & grip force (N). Local `.env` & Colab Secrets auto-loading. |
| **360° 3D Object Reconstruction** | **Implemented (Colab GPU)** | **Grounded-SAM-2** with dense hand/forearm negative prompts + static-background and skin-mask rejection, paired with side-by-side 360° GPU plugins (**`Hunyuan3D-2mini`**, **`SF3D / TripoSR`**, **`TripoSG`**) and Level-1 CAD retrieval. |
| **Colab GPU Cache & Incremental Drive Export** | **Implemented (95%)** | Persistent `MyDrive/Praxis_Model_Cache/` (~10 GB weights cached once), CRLF-safe SHA-256 `pipeline_fingerprint` dirty-flag cache (`[DRIVE CACHE HIT]` in 0.1s), live per-clip export (`MyDrive/Praxis_Outputs/live/`), and atomic incremental `praxis_studio_bundle.zip` backup after every newly computed clip. |
| **Downstream Robot Policy & MuJoCo 3.x** | **Verified on DexYCB** | `PraxisActionChunkingPolicy` (H=8) trained on 90,393-frame LeRobot Parquet dataset: **`15.68 mm`** step-1 error, **`98.2%`** closed-loop stability, **`100.0%`** MuJoCo 3.x physics stability. |
| **Praxis Studio Web App** | **Production-ready (95%)** | Interactive Three.js WebGL studio (`http://127.0.0.1:8055`) with synchronized 2D/3D playback, 3D mesh engine switcher, translucent dermis + bone hand rig, multi-object 3D rendering, 4-robot live retargeting (**Unitree H1**, **Tesla Optimus**, **ALOHA**, **Franka Panda**), MuJoCo 3.x simulator, Quality Gate badges, and Quarantine tab. |

---

## 2. Optional API Key Setup (Safe Local `.env` Workflow)

Praxis runs **100% offline with zero API keys** via the verified local physical catalog and free Wikipedia grounding. To enable live visual object recognition (brand/model, weight, dimensions, function):

1. Copy `.env.example` to `.env` in the repository root:
   ```bash
   cp .env.example .env
   ```
2. Add **at least one** key to `.env`:
   - `GEMINI_API_KEY` *(Recommended — Free Tier on Google AI Studio `https://aistudio.google.com/apikey`, no credit card required)*
   - `SERPAPI_API_KEY` *(Google Lens visual matches — ~100 free searches/month)*
   - `GOOGLE_VISION_API_KEY` *(Google Cloud Vision `WEB_DETECTION` — 1,000 free/month, requires GCP billing)*
3. Restart Praxis Studio. `VisualObjectIdentifier` loads `.env` automatically without exposing secrets in the UI.

> [!CAUTION]
> **Never commit secrets**: `.env`, `.env.*` (except `.env.example`), `*.key`, `*.pem`, and `google-credentials*.json` are excluded in `.gitignore`.

---

## 3. Roadmap & Remaining Milestones

### Stage 1 — Core Engine, 10× DexYCB Benchmark & Downstream Policy (Completed)
* 2,936 calibrated multi-view DexYCB sequences (90,393 frames), 7-frame `TemporalHandLifterNet`, analytical rigid SDF barrier, LeRobot Parquet mass exporter, and `PraxisActionChunkingPolicy` (H=8) verified in MuJoCo 3.x.

### Stage 2 — Autonomous Colab GPU Stack, Quality Gates & Multi-Object Registry (Completed)
* WiLoR GPU bimanual hands, Grounded-SAM-2 + Hunyuan3D / SF3D / TripoSR / TripoSG plugins, 5-gate input + 4-gate output quality gates with Quarantine, Grasp-Coupled 6-DoF rigid attachment, Dynamic Multi-Object Scene Registry (`<= 1 object per hand`), and incremental per-clip Google Drive backup.

### Stage 3 — Multi-Object 3D Mesh Reconstruction, Constrained Robot Retargeting & Full-Scene MuJoCo (Completed / Active Scaling)
1. **Per-Object 3D Textured Meshes for Secondary Tools & Sequential Objects (`reconstruct_secondary_object_sam2`)**:
   * Implemented: SAM-2 + Hunyuan3D/TripoSR/TripoSG reconstructs individual `.obj` meshes (`{clip_id}_obj{k}.obj`) for every manipulated object discovered by Florence-2 → Gemini Vision (with ungrasped-frame `2.0x` priority, multi-interval `[t_in → t_out]` lifecycles, and HSV identity separation), rendered live in Praxis Studio via `OBJLoader` and packaged into `praxis_lerobot_complete_bundle.zip`.
2. **Full Robot Hand Specs & Constrained IK Retargeter (`src/studio/robot_specs.py`, `src/feasibility/robot_hand_retargeter.py`)**:
   * Implemented: Complete motor velocity (`rad/s`), gear ratio, spread limits, link masses, and official URDF source links for **Unitree H1**, **Tesla Optimus Gen-2**, **ALOHA ViperX**, and **Franka Panda**, with live constrained retargeting (`GET /api/clip/{clip_id}/retarget/{robot_id}`).
3. **Full-Scene MuJoCo 3.x Replay & YouTube Multi-Robot Benchmark (`scripts/evaluate_youtube_policy_mujoco.py`)**:
   * Implemented & verified: Dynamic scene-specific MJCF replay under gravity (`-9.81 m/s²`) and `0.5 N` impulse disturbance across all accepted YouTube clips × 4 robot hands — **`100%` grasp survival** recorded in `docs/benchmarks/youtube_policy_mujoco_results.json`.
4. **Remaining Stage 3 Scaling Items**:
   * Optional 100% local **Ollama** VLM provider (`qwen2.5vl` / `llama3.2-vision`) alongside Gemini Vision.
   * Official STL visual mesh bundling for Unitree H1 / ALOHA / Franka in Three.js viewport.
   * Multi-dataset MoCap expansion (`3,000 → 15,000+` sequences: DexYCB + HO3D-v3 + OakInk + ARCTIC).

### Stage 4 — Cloud Production Scaling & Real-Robot Transfer (Planned)
* Containerized Spot GPU workers (GCP L4 / A10G), targeting **45–65 certified episodes/hour** at **\$0.15–\$0.30/demo** (see [`THROUGHPUT_AND_UNIT_ECONOMICS.md`](THROUGHPUT_AND_UNIT_ECONOMICS.md)), and Hugging Face Hub LeRobot policy benchmarking (**ACT**, **Diffusion Policy**, **$\pi_0$**).

---

## 4. Quickstart & Test Suite

* **Launch Praxis Studio**: Double-click [`start_web_browser.bat`](../start_web_browser.bat) (Windows) or run `python src/studio/run.py 8055` → open **`http://127.0.0.1:8055`**.
* **Run Full Test Suite**:
  ```bash
  python -m pytest tests/ -v
  ```
