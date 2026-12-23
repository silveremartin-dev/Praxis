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
| **360° 3D Object Reconstruction & Opsis Bridge** | **Production-ready (95%)** | Delegated 100% to standalone **`opsis`** package (`zero code duplication`, `-4,102` lines removed). Supports **"Opsis produces, Praxis consumes"** via `--opsis-outputs-dir` / `MyDrive/Opsis_Outputs/` (consuming Opsis `.obj`, `CoACD` hulls, and `scene_objects` directly while Praxis runs hands + physics). Colab aligned to `transformers==4.49.0`, `pyfqmr`, `coacd`. |
| **Colab GPU Cache & Incremental Drive Export** | **Implemented (95%)** | Persistent `MyDrive/Praxis_Model_Cache/` (~10 GB weights cached once), CRLF-safe SHA-256 `pipeline_fingerprint` dirty-flag cache (`[DRIVE CACHE HIT]` in 0.1s), live per-clip export (`MyDrive/Praxis_Outputs/live/`), and atomic incremental `praxis_studio_bundle.zip` backup after every newly computed clip. |
| **Downstream Robot Policy & MuJoCo 3.x** | **Verified on DexYCB** | `PraxisActionChunkingPolicy` (H=8) trained on 90,393-frame LeRobot Parquet dataset: **`15.68 mm`** step-1 error, **`98.2%`** closed-loop stability, **`100.0%`** MuJoCo 3.x physics stability. |
| **Semantic Task Graph & Skill Library** | **Implemented (V1)** | Contact-transition gesture segmentation + single-call **Gemini Vision** storyboard enrichment (`src/semantics/task_graph_extractor.py`) producing per-clip step-by-step recipes (`task_graph`, `phases`, canonical skill verbs, tools, targets, preconditions/postconditions) and a cross-video **Manipulation Skill Library** (`data/skill_library/catalog.json`, `/api/skill-library`). |
| **Praxis Studio Web App** | **Production-ready (98%)** | Interactive Three.js WebGL studio (`http://127.0.0.1:8055`) with synchronized 2D/3D playback, translucent dermis + bone hand rig, multi-object 3D rendering, official bundled **URDF STL visual meshes** (`STLLoader.js`) for **Unitree H1**, **ALOHA ViperX**, and **Franka Panda** (plus **Tesla Optimus** kinematic rig), MuJoCo 3.x simulator with **CoACD multi-hull collision**, Quality Gate badges, Quarantine tab, and live Semantic Task Graph + Skill Library browser. |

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

### Stage 3 — Multi-Object 3D Mesh Reconstruction, Constrained Robot Retargeting, Opsis Bridge & Full-Scene MuJoCo (Completed)
1. **Zero-Friction Opsis → Praxis Bridge ("Opsis Produces, Praxis Consumes")**:
   * Implemented: All 10 object-extraction modules in Praxis delegate directly to the standalone `opsis` package (`zero code duplication`). `run_youtube_e2e_pipeline.py`, `praxis_cli.py` (`--opsis-outputs-dir`), and `praxis_youtube_ingestion_gpu.ipynb` (`USE_OPSIS_DRIVE_OUTPUTS`, `transformers==4.49.0`, `pyfqmr`, `coacd`) consume pre-computed Opsis object packs/zips directly while Praxis runs bimanual hands (WiLoR / `TemporalHandLifterNet`), EasyHOI/HOLD contact refinement, SDF barriers, MuJoCo, and LeRobot export.
2. **CoACD Multi-Hull Convex Collision in MuJoCo 3.x & YouTube Multi-Robot Benchmark**:
   * Implemented & verified: `MuJoCoVerifier.build_coacd_mjcf_collision` splits Opsis `*_collision.obj` CoACD decompositions into per-hull `<mesh>` + `<geom type="mesh">` MJCF collision assets with rotational grasp damping. Verified across all accepted YouTube clips × 4 robot hands under gravity (`-9.81 m/s²`) and `0.5 N` impulse disturbance — **`100%` grasp survival** (`docs/benchmarks/youtube_policy_mujoco_results.json`).
3. **Official URDF STL Visual Meshes & Constrained IK Retargeter (`src/studio/robot_specs.py`, `src/feasibility/robot_hand_retargeter.py`)**:
   * Implemented: Bundled official open-source URDF STL meshes (`data/models/robots/`) for **Unitree H1**, **ALOHA ViperX**, and **Franka Panda** rendered live in Three.js via offline `STLLoader.js` (with procedural fallback and **Tesla Optimus Gen-2** kinematic proxy).
4. **Multi-Dataset MoCap Suite & Cross-Repo Contract Tests**:
   * Implemented & verified: Unified adapters (`src/ingestion/mocap_dataset_adapters.py`) and benchmark runner (`scripts/run_multidataset_mocap_benchmark.py`) covering **DexYCB**, **HO3D-v3**, **OakInk**, and **ARCTIC** (`docs/benchmarks/multidataset_mocap_results.json`), plus automated Opsis ↔ Praxis integration contract tests (`tests/integration/test_opsis_praxis_contract.py`).
   * *Architecture decision*: **Gemini Vision (Free Tier)** remains the default VLM provider (higher accuracy & zero local VRAM footprint compared to local Ollama).

### Stage 4 — Dual-Stream Praxis + Opsis Orchestration, Homogeneous 3D Dynamics & Cloud Scaling (In Progress / Planned)
1. **Dual-Stream Architecture (`Praxis` Hands + `Opsis` Object Bag — Zero 3D Mesh Generation / Zero Gemini 3D in Praxis)**:
   * On any new video, **Praxis launches a dual stream**:
     * **Stream A (Praxis)**: extracts 3D bimanual hands (`WiLoR` / `TemporalHandLifterNet`).
     * **Stream B (Opsis)**: Praxis dispatches the video to **Opsis**, which handles the entire object decision tree internally (Opsis Phase 8): *(1)* video already known → instant cache hit; *(2)* unknown video with known objects recognized on keyframes → canonical mesh retrieval from Opsis's global catalog + `bbox_2d` (skipping redundant 3D mesh generation unless `--force-reconstruct` is set); *(3)* new objects → full 3D reconstruction + catalog registration.
   * **Praxis Dynamic 3D Sandbox (Implemented)**: Once both streams return, Praxis reconciles the **homogeneous object bag** (`scene_objects[0..N]`, no rigid "primary workpiece" privilege) + `bbox_2d` + 3D hands into a physically certified 3D manipulation scene: dense 30 fps 2D optical-flow tracking (`dense_object_tracker_2d.py`), visual Render-and-Compare initial 3D orientation (`visual_6dof_orienter.py`), 2D-anchored hand alignment + 1.6G kinematic limiter (`joint_scene_physics.py`), projective 2D→3D placement, tilted 3D support plane + ground floor, SDF non-penetration (hollow-container aware), open-hand vs. bimanual grasp physics, and live 45° trapezoid glass-cage overlays.
2. **Semantic Task Graph & Global Manipulation Skill Library ("Gesteme Catalog") (V1 Implemented)**:
   * **Step-by-Step Gesture & Recipe Extraction (`src/semantics/task_graph_extractor.py`)**: Automatically segments every clip along physical contact-state transitions (`RESTING_ON_SUPPORT` ↔ `HELD_LH / HELD_RH / HELD_BIMANUAL` ↔ `NESTED_IN_CONTAINER`) and enriches each step via 1-call **Gemini Vision** storyboard analysis into a canonical skill taxonomy (`pick_up`, `place_on`, `slide_open`, `extract_from`, `insert_into`, `turn_twist`, `unscrew`, `pry_open`, `inspect_rotate`, `point_at`, etc.) with tool/target bindings and physical preconditions/postconditions stored directly in scene metadata.
   * **Cross-Video Skill Library (`src/semantics/skill_library.py` → `data/skill_library/catalog.json`)**: Mirror of Opsis's `object_library/catalog.json` for manipulation verbs — aggregates certified 3D gesture trajectories per canonical skill for generalist skill-policy training in MuJoCo and symbolic TAMP / System-2 planners.
3. **Dense GPU Out-of-Plane 6-DoF Rotation & Cloud Production Scaling**:
   * Dense GPU 6-DoF visual rotation tracking (**FoundationPose**) for unconstrained in-hand reorientation.
   * Containerized Spot GPU workers (GCP L4 / A10G), targeting **45–65 certified episodes/hour** at **\$0.15–\$0.30/demo** (see [`THROUGHPUT_AND_UNIT_ECONOMICS.md`](THROUGHPUT_AND_UNIT_ECONOMICS.md)), and Hugging Face Hub LeRobot policy benchmarking (**ACT**, **Diffusion Policy**, **$\pi_0$**).

---

## 4. Quickstart & Test Suite

* **Launch Praxis Studio**: Double-click [`start_web_browser.bat`](../start_web_browser.bat) (Windows) or run `python src/studio/run.py 8055` → open **`http://127.0.0.1:8055`**.
* **Run Full Test Suite**:
  ```bash
  python -m pytest tests/ -v
  ```
