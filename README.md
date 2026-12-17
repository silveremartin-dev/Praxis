# Praxis: Video-to-Physical-Digital-Twin (V2PDT)

[![Open YouTube Ingestion in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/silveremartin-dev/Praxis/blob/main/notebooks/praxis_youtube_ingestion_gpu.ipynb)
[![Open Solver Training in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/silveremartin-dev/Praxis/blob/main/notebooks/praxis_train_solver_gpu.ipynb)

Automated data-engineering engine transforming monocular in-the-wild web videos (YouTube) into collision-free, contact-certified 3D physical digital twins and Hugging Face **LeRobot** datasets for humanoid robot manipulation.

> [!IMPORTANT]
> ### Prime Directive: Frame-by-Frame Real-Time Hand Synchronization
> - **Biocompatible Metric Scale Grounding**: Adult human hand geometry (palm breadth $\approx 78\text{ mm}$, hand length $[150, 250]\text{ mm}$) calibrates monocular video pixels to metric millimeters without markers.
> - **Direct Video-Driven Kinematics**: Both Left Hand (LH) and Right Hand (RH) 3D poses follow true frame-by-frame pixel observations under strict first-person POV laws (spatial chirality, non-superposition, anti-teleportation spike filtering, and occlusion gap bridging).
> - **Automated Physical Grounding**: `PhysicalSpecResolver` resolves verified dimensions (mm), mass (g), material density, and friction from curated specs and live web lookups.
> - **1:1 Video-to-3D Superposition Mode**: Direct HTML5 Canvas overlay of the 21-joint skeleton and workpiece bounding box over video frames to visually verify alignment.

---

## End-to-End GPU Architecture

Praxis executes a modular, zero-hardcoding pipeline runnable locally (CPU) or at scale on Google Colab GPU (`notebooks/praxis_youtube_ingestion_gpu.ipynb`):

1. **Automated Action Slicing & 5-Gate Input Pre-Controls (`src/ingestion/automated_slicer.py`, `input_validator.py`)**: Detects continuous single-shot manipulation clips and validates 5 intake gates (`continuous_shot`, `hands_present`, `object_manipulated`, `hand_scale_framing`, `front_view_pov`).
2. **RGB-to-3D Bimanual Hand Solver (`src/pose_extraction/wilor_hand_solver.py` + `monocular_hand_solver.py`)**:
   - **WiLoR GPU** ViT 3D hand mesh solver with calibrated metric PnP perspective translation and adult palm scale anchoring (`86 mm`), paired with **MediaPipe + 7-frame `TemporalHandLifterNet`** CPU fallback.
   - Enforces chirality-aware LH/RH tracking, bimanual 2D finger-touch depth coupling, anti-teleportation spike filtering, and occlusion gap bridging.
3. **Grounded-SAM-2 + 3-Engine 360° 3D Object Reconstruction (`src/pose_extraction/grounded_sam2_detector.py`, `sam2_object_reconstructor.py`, `object_3d_plugins.py`)**:
   - **GroundingDINO** + **SAM 2** with dense hand/forearm negative prompts (`label=0`), static-background box rejection, and YCrCb/HSV skin-mask rejection.
   - **2-Level 3D Object Plugin Registry**: Level-1 CAD catalog + Level-2 360° generative GPU plugins (**`Hunyuan3D-2mini`**, **`SF3D / TripoSR`**, **`TripoSG`**) exported side-by-side and selectable live in Praxis Studio.
4. **Grasp-Coupled 6-DoF & Dynamic Multi-Object Scene Registry (`src/physics_sanitizer/kinematic_physics_constraints.py`, `src/dynamics/scene_object_registry.py`, `visual_object_identifier.py`)**:
   - Enforces `<= 1 active object per hand` and rigid grasp attachment (`T_obj(t) = T_hand(t) · T_offset`) so objects move in phase with the grasping hand and stay locked when released.
   - Tracks multi-object lifecycles (`t_appear`, `t_disappear`, `held_by`, `role`, `function`, `mass_g`, `dims_mm`, `min_grip_force_n`) with pluggable **Gemini Vision / Google Vision / SerpApi Google Lens** + web physical grounding.
5. **Rigid Whole-Hand SDF Barrier & Physical Laws (`src/physics_sanitizer/`)**:
   - Rigid bone-length & joint-limit invariance (`0.00 mm` bone stretching), wrist angular velocity bounds ($\le 10\text{ rad/s}$), solid tabletop support plane, analytical **Rigid SDF Non-Penetration Barrier** ($\text{SDF} \ge 0.5\text{ mm}$), and inter-hand separation ($\text{LH} \cap \text{RH} = \emptyset$, $\ge 8\text{ mm}$).
6. **4-Gate Output Quality Filter, Quarantine & Incremental Colab Drive Sync (`src/feasibility/yield_filter.py`, `scripts/run_youtube_e2e_pipeline.py`)**:
   - Isolates clips failing input or output gates into **Quarantine** (`/api/clips/rejected`) so they never pollute active clips or LeRobot exports.
   - CRLF-safe SHA-256 `pipeline_fingerprint` cache (`MyDrive/Praxis_Cache/clips/`), live per-clip export (`MyDrive/Praxis_Outputs/live/`), and atomic incremental `praxis_studio_bundle.zip` backup.

---

## Verified 10× Multi-View Monocular 3D Solver Benchmark (DexYCB)

Benchmarked strictly on **2,936 real multi-view DexYCB sequences (`90,393` frames across 4 subjects × 8 calibrated cameras × 20 YCB objects)** with zero multi-view data leakage (`2,367` train views / `569` unseen test views):

| Model / Evaluation Split | Train Views | Abs 3D MPJPE Mean | Abs Median (P50) | Root-Rel 3D MPJPE Mean | Root-Rel Median (P50) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Untrained Geometric Baseline | 0 | `191.29 mm` | — | `55.81 mm` | — |
| Single-Frame MLP (1 cam, 3 subjects) | 235 | `36.44 mm` | `28.93 mm` | `17.92 mm` | `15.62 mm` |
| **10× Temporal Lifter — Canonical Cam (80 unseen seqs)** | **2,367** | **36.53 mm** (−81%) | **26.39 mm** | **17.73 mm** (−68%) | **14.35 mm** |
| **10× Temporal Lifter — All 8 Cameras (569 unseen views)** | **2,367** | **42.01 mm** | **30.22 mm** | **17.56 mm** | **14.06 mm** |

![Praxis 10x Scaling Curve — 7-Frame Temporal Lifter on Unseen DexYCB Test Set](docs/benchmarks/scaling_curve.png)

* **Full 10× scaling report & per-object tables**: [`docs/BENCHMARK.md`](docs/BENCHMARK.md)
* **Mass LeRobot Parquet Export**: Exports **DexYCB (2,936 episodes / 90,393 frames) + all certified YouTube clips** (excluding Quarantine) into unified Parquet (`frames.parquet`, `episodes.parquet`, `info.json`) + complete `.zip` bundle with per-scene `.obj/.mtl/.png` meshes.
* **Downstream Robot Imitation Policy (`PraxisActionChunkingPolicy`, H=8)**: Trained on the exported LeRobot Parquet dataset — **15.68 mm** step-1 open-loop action error, **98.2%** closed-loop rollout stability, **16.95 mm** median grasp aperture match, and **100.0%** MuJoCo 3.x forward physics stability.
* **In-the-Wild YouTube Multi-Robot MuJoCo 3.x Replay (`scripts/evaluate_youtube_policy_mujoco.py`)**: Full-scene dynamic replay under gravity + `0.5 N` impulse across **Unitree H1**, **Tesla Optimus Gen-2**, **ALOHA ViperX**, and **Franka Panda** — **`100%` grasp survival** ([`docs/benchmarks/youtube_policy_mujoco_results.json`](docs/benchmarks/youtube_policy_mujoco_results.json)).

---

## Praxis Studio — Interactive 3D Web Studio & Physics Verifier

Praxis Studio provides side-by-side synchronized video playback, 1:1 2D/3D skeleton superposition, interactive Three.js 3D digital twin inspection, live 3D object engine comparison (`Hunyuan3D` / `TripoSG` / `SF3D` / `CAD`), robot hand retargeting (**Unitree H1**, **Tesla Optimus**, **ALOHA**, **Franka Panda**), and native **MuJoCo 3.x** forward physics verification.

### Live Visual Showcase (YouTube In-the-Wild → 3D Digital Twin)

**1. 1:1 Video-to-3D Hand Skeleton & Workpiece OBB Superposition**
![1:1 Video-to-3D Superposition on YouTube Clips](docs/images/youtube_superposition_showcase.png)

**2. Full Praxis Studio — Synchronized 2D Video, Textured 3D Workpiece & MuJoCo 3.x Inspector**

| PS5 DualSense Controller (WiLoR GPU + Hunyuan3D 360° Mesh) | Drop Key Rim Cylinder (Bimanual LH/RH Tracking + 6-DoF) |
| :---: | :---: |
| ![Praxis Studio — PS5 DualSense](docs/images/praxis_studio_dualsense.jpg) | ![Praxis Studio — Bimanual Drop Key](docs/images/praxis_studio_bimanual_dropkey.jpg) |

### Launch
* **Windows**: Double-click `start_web_browser.bat`
* **Linux / macOS**: Run `./start_web_browser.sh`
* **Python CLI**:
```bash
python src/studio/run.py 8055
```
Then open **`http://127.0.0.1:8055`** in your browser.

---

## Throughput & Unit Economics

A realistic financial model accounts for the **7-stage attrition funnel**, where over 98% of raw uncurated YouTube video is automatically rejected (unstable camera, occlusions, SDF violations, URDF limits). Full analysis in [`docs/THROUGHPUT_AND_UNIT_ECONOMICS.md`](docs/THROUGHPUT_AND_UNIT_ECONOMICS.md).

| Cost & Throughput Metric | Human VR Teleoperation | Offshored Egocentric Filming (iPhone / GoPro) | Praxis Automated Engine (Spot GPU) |
| :--- | :---: | :---: | :---: |
| **Direct Labor Rate** | \$25 - \$45 / hr | **\$1.50 - \$3.00 / hr** (~\$10 - \$20 / day offshore) | **\$0.00 (100% Autonomous)** |
| **Hourly Production Rate** | 1.2 - 2.5 demos / hr | 6 - 12 raw RGB clips / hr | **45 - 65 certified 3D episodes / hr** |
| **3D Pose & Contact Guarantee** | Subject to operator drift | **Raw RGB only** (requires \$2 - \$6 / clip 3D labeling & QA) | **Certified 3D + SDF >= 0 mm (Zero manual QA)** |
| **All-in Unit Cost / Usable Demo** | **\$35.00 - \$65.00** | **\$2.50 - \$8.00** (filming + 3D QA + logistics) | **\$0.15 - \$0.30** |

---

## Repository Structure

```text
Praxis/
├── AGENTS.md                       # Engineering directives & physical invariants
├── README.md                       # Project overview, benchmarks & quickstart
├── requirements.txt                # Core Python dependencies
├── start_web_browser.bat / .sh     # One-click Praxis Studio launchers
│
├── notebooks/
│   ├── praxis_youtube_ingestion_gpu.ipynb  # Colab GPU batch video -> 3D digital twin pipeline
│   └── praxis_train_solver_gpu.ipynb       # Colab GPU training for TemporalHandLifterNet & ACT policy
│
├── data/
│   ├── youtube_curated_sources.json        # Curated POV tabletop YouTube manifest (11 sources)
│   ├── clips/                              # Sliced manipulation sub-videos (.mp4) & metadata (.json)
│   ├── models/                             # Pretrained weights (`praxis_3d_lifter.pt`) & metric `.obj` meshes
│   └── processed/                          # Solved trajectories & LeRobot Parquet datasets
│
├── docs/
│   ├── ARCHITECTURE.md                     # Technical specification & mathematical formulations
│   ├── BENCHMARK.md                        # 10x DexYCB scaling & downstream ACT policy benchmarks
│   ├── ROADMAP.md                          # Merged project state, API key setup (.env) & technical roadmap
│   ├── SOURCES_AND_PROVENANCE.md           # Curated video sources, 3D models & licenses
│   └── THROUGHPUT_AND_UNIT_ECONOMICS.md    # Attrition funnel & unit economics analysis
│
├── scripts/
│   ├── run_youtube_e2e_pipeline.py         # End-to-end YouTube -> 3D twin CLI with dirty-flag cache
│   ├── export_lerobot_dataset.py           # Hugging Face LeRobot Parquet exporter
│   ├── train_temporal_lifter_10x.py        # 7-frame TemporalHandLifterNet trainer
│   ├── train_lerobot_policy.py             # Action Chunking Policy (ACT) trainer & MuJoCo evaluator
│   └── ingest_dexycb_10x_multiview.py      # 10x multi-view DexYCB shard builder
│
├── src/                                    # Generic, reusable engine modules (zero video hardcoding)
│   ├── ingestion/                          # Automated video slicer & quality auditor
│   ├── pose_extraction/                    # WiLoR GPU, Temporal Lifter, Grounded-SAM-2, 3D plugins, 6-DoF
│   ├── physics_sanitizer/                  # Analytical SDF barrier & 5 physical laws
│   ├── dynamics/                           # Web/manifest physical grounding & inverse dynamics
│   ├── feasibility/                        # URDF IK auditor, MuJoCo 3.x verifier & Yield Filter
│   ├── exporter/                           # LeRobot Parquet / Rerun exporter
│   ├── policy/                             # Downstream Action Chunking Policy (`PraxisActionChunkingPolicy`)
│   └── studio/                             # Praxis Studio FastAPI backend & Three.js WebGL frontend
│
└── tests/                                  # Mirrored pytest suite
```

## License

Released under the **MIT License** — see [`LICENSE`](LICENSE).
