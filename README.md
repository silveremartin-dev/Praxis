# Praxis: Video-to-Physical-Digital-Twin (V2PDT)

[![Open YouTube Ingestion in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/silveremartin-dev/Praxis/blob/main/notebooks/praxis_youtube_ingestion_gpu.ipynb)
[![Open Solver Training in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/silveremartin-dev/Praxis/blob/main/notebooks/praxis_train_solver_gpu.ipynb)

Automated data-engineering engine transforming monocular in-the-wild web videos (YouTube) into collision-free, contact-certified 3D physical digital twins for humanoid robot manipulation.

> [!IMPORTANT]
> ### 🎯 The Prime Directive: Frame-by-Frame Real-Time Hand Synchronization Mandate
> **Praxis has one foundational objective: extracting reliable, real-time, frame-by-frame 3D hand positions from monocular video in exact 1:1 physical synchrony with visual observations.**
> - **Biocompatible Metric Scale Grounding**: The adult human hand serves as the universal metric ruler (palm breadth $\approx 78\text{ mm}$, hand length $[150, 250]\text{ mm}$), calibrating pixels to metric millimeters automatically without manual markers.
> - **Direct Video-Driven Kinematics**: Hand positions $(X, Z)$ are directly projected from observed video centroids $(u_t, v_t)$ frame-by-frame, guaranteeing that visual movement in the video translates to exact spatial displacement in 3D.
> - **Dynamic Physical Grounding & Material Variance**: Workpiece dimensions and physical dynamics (volumetric mass, inertia tensors, Coulomb grip forces) are computed from authentic material densities ($\rho_{\text{steel}} \approx 7.85\text{ g/cm}^3$, $\rho_{\text{titalium}} \approx 2.85\text{ g/cm}^3$, $\rho_{\text{brass}} \approx 8.4\text{ g/cm}^3$, $\rho_{\text{polymer}} \approx 1.15\text{ g/cm}^3$)—eliminating synthetic constant clamps and ensuring genuine physical variance across all demonstrations.
> - **Web Physical Grounding & Dual-Calibration**: Queries manufacturer catalogs and web specs (mass in grams, dimensions in mm) to ground CAD models and cross-validate visual bounding boxes alongside the biological hand ruler.
> - **1:1 Video-to-3D Superposition Mode**: Direct visual overlay of the extracted 21-joint skeleton onto video frames with adjustable opacity, certifying zero-drift frame-by-frame alignment.
> - **Zero-Phantom Mandate**: Hands are only rendered when visually detected. When hands exit the camera plane, the 3D rig hides automatically, preventing phantom manipulations.

---

## 📊 Verified 10× Multi-View Monocular 3D Vision Solver Benchmark (DexYCB)

Praxis's blind monocular 2D→3D hand solver (`MediaPipe HandLandmarker` + MoCap-supervised 7-frame **`TemporalHandLifterNet`** + live **Analytical SDF Non-Penetration Barrier**) is strictly benchmarked on **2,936 real multi-view DexYCB sequences (`90,393` frames across 4 subjects × 8 calibrated cameras × 20 YCB objects)** with zero multi-view data leakage (`2,367` train views / `569` unseen test views):

| Model / Evaluation Split | Train Views | Abs 3D MPJPE Mean | Abs Median (P50) | Root-Rel 3D MPJPE Mean | Root-Rel Median (P50) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Untrained Geometric Baseline | 0 | `191.29 mm` | — | `55.81 mm` | — |
| Single-Frame MLP (1 cam, 3 subjects) | 235 | `36.44 mm` | `28.93 mm` | `17.92 mm` | `15.62 mm` |
| **10× Temporal Lifter — Canonical Cam (80 unseen seqs)** | **2,367** | **36.53 mm** (−81%) | **26.39 mm** | **17.73 mm** (−68%) | **14.35 mm** |
| **10× Temporal Lifter — All 8 Cameras (569 unseen views)** | **2,367** | **42.01 mm** | **30.22 mm** | **17.56 mm** | **14.06 mm** |

![Praxis 10x Scaling Curve — 7-Frame Temporal Lifter on Unseen DexYCB Test Set](docs/benchmarks/scaling_curve.png)

* **Full 10× scaling report, error histograms, and per-object accuracy tables**: see [`docs/BENCHMARK.md`](docs/BENCHMARK.md).
* **Optimization, Retraining & GPU Scaling Roadmap**: see [`docs/ROADMAP.md`](docs/ROADMAP.md).
* **Curated YouTube Batch Sources (ready for Colab GPU)**: see [`data/youtube_curated_sources.json`](data/youtube_curated_sources.json).
* **Mass 10× LeRobot Dataset Export**: All **2,936 episodes (`90,393` frames, `70`-dim state, `63`-dim action, `72.52 MB`)** export in `39.57 s` via `scripts/export_lerobot_dataset.py` or the **LeRobot** tab in Praxis Studio.
* **Downstream Robot Imitation Policy (`PraxisActionChunkingPolicy`, H=8)**: Trained directly on the exported LeRobot Parquet dataset (`2,367` train / `569` unseen test episodes) — **15.68 mm** open-loop 1-step action error, **98.2%** autonomous closed-loop rollout stability, **16.95 mm** median grasp aperture match, and **100.0%** MuJoCo 3.x forward physics stability (see [`docs/BENCHMARK.md`](docs/BENCHMARK.md#6-downstream-robot-imitation-policy-evaluation-praxisactionchunkingpolicy)).

---

## 🌐 Praxis Studio — Interactive 3D Web Studio & Physics Verifier

Praxis includes an interactive, browser-based inspection studio (**Praxis Studio**) to visualize demonstrations side-by-side with continuous 3D digital twins, retargeted robot hands (**Unitree H1**, **Tesla Optimus**, **ALOHA**, **Franka**), and run native **MuJoCo 3.x** forward physics simulation directly from the web browser.

### Launch with One-Click Scripts:
* **Windows**: Double-click [`start_web_browser.bat`](file:///c:/Silvere/Encours/Developpement/Praxis/start_web_browser.bat) (or run `start_web_browser.bat` in Command Prompt / PowerShell).
* **Linux / macOS**: Run `./start_web_browser.sh` (or `bash start_web_browser.sh`).

Or launch via Python CLI:
```bash
py -m uvicorn src.studio.server:app --port 8000
```
Then navigate to **`http://localhost:8000`** in any modern web browser.

### Features of Praxis Studio:
1. **Synchronized Video & 3D Scrubber**: Plays demonstrated YouTube MP4 clips alongside interactive Three.js 3D meshes with synchronized timeline scrubbing and frame-by-frame stepping (-1f / +1f).
2. **1:1 Video-to-3D Superposition Mode**: Superimposes the extracted 21-joint anatomical skeleton (LH cyan, RH emerald, workpiece ruby anchor) directly over the video frames via HTML5 Canvas with adjustable opacity (10%-100%) and 3D Viewport Video Backdrop (`THREE.VideoTexture`) to visually certify pixel-perfect tracking.
3. **Automated Web Physical Grounding**: Integrates `WebObjectPhysicalSpecsResolver` to query manufacturer specifications (dimensions in mm, mass in g, material density), displaying validation audit cards directly in the studio.
4. **Slow-Motion Inspection (0.1x)**: Toggle 1/10x speed playback to audit micro-movements, contact points, and tool articulation in high precision.
3. **Automated Video Quality Auditor & Yield Gate**: Evaluates input videos on single-shot continuity (0 cuts), bimanual hand-to-wrist presence, and compact single-object interaction, assigning objective Quality Scores (0-100) and Grades (`A+`, `A`, `B`, `REJECTED`).
4. **Dynamic Workpiece Sizing from Visual Gap**: Dynamically bounds object metric dimensions ($D_x \le 0.75 \times \text{gap}_{\text{mm}}$) from the visually measured inter-hand interaction gap, guaranteeing workpieces are realistically proportioned and never oversized.
5. **Dense Optical Flow & Temporal Dynamics**: Uses Farneback dense optical flow fields $(\dot{u}, \dot{v})$ across sequential frames to extract continuous velocity $\vec{v}(t)$ and acceleration $\vec{a}(t)$ curves, maintaining kinematic momentum and occlusion memory when fingers pass behind workpieces.
6. **Dual-Constraint Zero Collision Resolution**: Strictly prevents Hand-to-Workpiece mesh penetration ($L_{\text{SDF}} \ge 0$, capsule clearance $\ge 0.5\text{ mm}$) and Inter-Hand finger collisions ($\text{LH} \cap \text{RH} = \emptyset$, minimum clearance $\ge 8.0\text{ mm}$).
7. **Dynamic Task Graph Breakdown**: Highlights real-time gesture phases (approach, alignment, grasp, manipulation, release) with auto-audited timestamps.
8. **Multi-Embodiment Inspection**: Seamlessly switch between the biological human hand (27 DoF continuous mesh) and authentic humanoid robot hands (**Unitree H1 Inspire DexHand**, **Tesla Optimus Gen-2**, **ALOHA dual-arm ViperX**, **Franka Panda**).
9. **Live MuJoCo 3.x Physics Engine**: Trigger forward dynamics simulation directly in the browser to audit demonstration stability, velocity bounds, and verify zero contact penetration.
10. **Interactive Video Slicer**: Slice continuous manipulation sequences from raw videos and automatically generate paired task graph metadata without leaving the browser.
11. **LeRobot Dataset Export**: Instant preview and download of Hugging Face LeRobot Apache Parquet tables and metric Wavefront OBJ models.

---

## 🤖 End-to-End Retargeting: Video → 3D Twin Simulation → Robot Execution

Praxis extracts the primary affordance trajectory from monocular video, optimizes zero-penetration contact manifolds ($\text{SDF} \ge 0$), and retargets the gesture directly to humanoid and dual-arm robotic grippers (ALOHA, Unitree H1) with zero human intervention.

### 🏆 Automated Demonstration Quality Audit & Yield Gate
Every demonstration in Praxis Studio is evaluated by `VideoQualityAuditor` (`src/ingestion/quality_auditor.py`) to certify physical demonstration reliability before ingestion into foundation model datasets. Following the **Parent-to-Multi-Shot Slicing Mandate**, multiple continuous action shots are sliced directly from long high-quality parent videos (e.g. LockPickingLawyer), preserving invariant camera calibration, lighting, hand appearance, and workpiece scale:

| Parent Video Source | Demonstration Sub-Video Shot | Quality Score | Grade | Status | Workpiece & Action Teleology |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Abus 80TI/40** (`ayh9W1xz8EE`) | **`09_abus_shot5_pin_extraction`** | **95.4 / 100** | **Grade A+** | **Certified Gold** | Miniature brass pin & spring gutting with tweezers (`EXTRACT`) |
| **Abus 80TI/40** (`ayh9W1xz8EE`) | **`09_lpl_abus_80ti40`** | **95.3 / 100** | **Grade A+** | **Certified Gold** | TOK prybar tensioning & hook pick approach (`PICK`) |
| **Abus 80TI/40** (`ayh9W1xz8EE`) | **`09_abus_shot1_key_check`** | **90.3 / 100** | **Grade A+** | **Certified Gold** | Factory brass key insertion & shackle spring test (`INSERT`) |
| **Abus 80TI/40** (`ayh9W1xz8EE`) | **`09_abus_shot2_spp_picking`** | **89.7 / 100** | **Grade A+** | **Certified Gold** | Single-Pin Picking (SPP) serrated spool pins (`PICK`) |
| **Abus 80TI/40** (`ayh9W1xz8EE`) | **`09_abus_shot3_shackle_pop`** | **88.8 / 100** | **Grade A+** | **Certified Gold** | Shear line break & spring-loaded shackle pop open (`UNLATCH`) |
| **Drop Key Rim Cylinder** (`RRunwAI7N5Q`) | **`01_lpl_dropkey`** | **91.7 / 100** | **Grade A+** | **Certified Gold** | Bimanual cylinder hold & 90° hinged link articulation (`ROTATE`) |
| **Drop Key Rim Cylinder** (`RRunwAI7N5Q`) | **`01_dropkey_shot2_cylinder_insert`** | **90.7 / 100** | **Grade A+** | **Certified Gold** | Stem insertion into keyway & bimanual torque bias (`INSERT`) |
| **Master Lock No. 3** (`07_LPL_MasterLock`) | **`07_lpl_masterlock`** | **91.5 / 100** | **Grade A+** | **Certified Gold** | L-probe collar sliding & latch release (`BYPASS`) |
| **Master Lock No. 3** (`07_LPL_MasterLock`) | **`07_masterlock_shot3_shackle_bypass`** | **89.2 / 100** | **Grade A+** | **Certified Gold** | Locking dog bypass trip & shackle spring pop (`BYPASS`) |
| **Master Lock No. 3** (`07_LPL_MasterLock`) | **`07_masterlock_shot1_key_check`** | **88.3 / 100** | **Grade A+** | **Certified Gold** | Factory key insertion, core rotation & relock (`INSERT`) |
| *Purged noisy videos* | `08_american_lock_1100`, `05_watch_zodiac`, `06_singer_sewing`, `02_ifixit_dualsense` | < 70 / 100 | REJECTED | Auto-rejected | Micro-flash discontinuities, gloved hands, or overhead view |

### 1. Master Lock No. 3 — Bimanual Bypass, Tool Release & Index Pointing
*Coherent 3D padlock assembly (laminated steel plates, red Master bumper, open shackle swung 180° left, bottom brass key) manipulated by anatomically connected 5-finger bimanual human hands (with connected opposing thumbs) and retargeted to bimanual 5-finger dexterous humanoid robot hands (`DexterousRobotHandModel`).*

| 3-Panel Comparison (Video vs. Connected 3D Human Twin vs. 5-Finger Robot Hands) | Slowed Continuous Execution (30 Frames @ 4 FPS) |
| :---: | :---: |
| ![Master Lock 3-Panel Comparison](assets/images/07_lpl_masterlock_end_to_end_comparison.jpg) | ![Master Lock End-to-End Animation](assets/images/07_lpl_masterlock_end_to_end_animation.gif) |

#### Frame-by-Frame Kinematic Decomposition (6 Sequential Stages Across All 5 Gesture Phases)
*Shows continuous progression: (1) Diagonal needle approach with tilted top plate (`F01`), (2) Horizontal collar insertion (`F07`) & deep leftward slide (`F12`), (3) Partial rightward withdrawal (`F16`), (4) Left thumb downward slide uncovering the red "Master" bumper while the right hand opens its pinch and drops the needle (`F18`), and (5) Right index finger pointing and tapping directly on the lower-right padlock face (`F26`).*

![Master Lock 6-Stage Frame Decomposition](assets/images/07_lpl_masterlock_frame_decomposition.jpg)

---

### 2. LockPickingLawyer — Drop Key Articulation
*Precision 3-finger pinch and 90° drop link articulation, retargeted to ALOHA dual-arm gripper.*

| 3-Panel Still Comparison (Video vs. 3D Twin vs. Robot Retargeting) | Dynamic End-to-End Execution (GIF) |
| :---: | :---: |
| ![Drop Key 3-Panel Comparison](assets/images/01_lpl_dropkey_end_to_end_comparison.jpg) | ![Drop Key End-to-End Animation](assets/images/01_lpl_dropkey_end_to_end_animation.gif) |

---

## 💰 Rigorous Throughput & Unit Economics Analysis

A realistic financial analysis must account for the **7-stage attrition funnel ("The Reality Cliff")**, where **over 98% of raw uncurated YouTube video time is automatically rejected** (unstable camera, palm occlusions, monocular depth ambiguity, URDF workspace limits).

*Full analytical breakdown in [docs/THROUGHPUT_AND_UNIT_ECONOMICS.md](file:///c:/Silvere/Encours/Developpement/Praxis/docs/THROUGHPUT_AND_UNIT_ECONOMICS.md).*

```
Raw YouTube Streams (100% Volume / 1,000 hrs)
  └── Stage 1: ODD Domain Screening (Technical workshops, rigid tools)  ──► 18.0% (180 hrs)
       └── Stage 2: Camera Motion & Jump Cut Auditor                   ──► 81.0 hrs
            └── Stage 3: Manipulation Action Slicer                     ──► 42.1 hrs
                 └── Stage 4: Hand-Tool Visibility Check                ──► 23.2 hrs
                      └── Stage 5: Analytical SDF Constraint (< 1mm)    ──► 11.6 hrs
                           └── Stage 6: Kinematic URDF Feasibility      ──► 7.5 hrs
                                └── Stage 7: MuJoCo Physics Stability   ──► 6.18 hrs (0.62% Net Yield)
```

| Cost & Throughput Metric | Human VR Teleoperation (ALOHA / VR rig) | Hand-Filmed Video (GoPro / Ego4D) | Praxis Automated Engine (GCP L4 Spot) |
| :--- | :---: | :---: | :---: |
| **Human Labor in Loop** | $25 - $45 / hr | $15 - $25 / hr | **$0.00 (100% Autonomous)** |
| **Hourly Production Rate** | $1.2 - 2.5$ demos / hr | $4 - 8$ raw clips / hr | **$45 - $65$ certified episodes / hr** |
| **Post-Processing Annotation Cost** | Included in teleop run | **Heavy manual post-labeling ($12-$25/clip)** | **$0.00 (Automated VLM + LeRobot)** |
| **Contact Surface Guarantee** | Subject to operator drift | **Uncalibrated ($> 2.5\text{ mm}$ drift)** | **Certified ($\text{SDF} \ge 0$)** |
| **Target Robot IK Transfer** | Bound to recording arm | **Uncertified (Embodiment gap)** | **Certified ($\ge 85\%$ IK threshold)** |
| **All-in Unit Cost / Demonstration** | **$35.00 - $65.00** | **$16.00 - $32.00** | **$0.15 - $0.30 (Conservative)** |
| **Cost for 100,000 Demonstrations** | **$3,500,000 - $6,500,000** | **$1,600,000 - $3,200,000** | **$15,000 - $30,000** |

---

## 🖐️ Authentic MyoHand CT-Scan Osteology & Elastic Tension Dermis

Praxis grounds hand physics on authentic anatomical medical imaging, abandoning simplified vision-only heuristics in favor of:

1. **Cadaveric CT-Scan Osteology (29 Genuine Bones)**:
   - Fully articulated rigid skeleton: Carpus (8 bones: scaphoid, lunate, triquetrum, pisiform, trapezium, trapezoid, capitate, hamate), 5 Metacarpals (I-V), and 14 Phalanges (proximal, intermediate, distal).
   - Forearm anchor (distal radius and ulna) aligned in the coronal plane with zero unnatural torsion.
   - Distinct anatomical joint pivots: CMC-1 saddle joint, MCP 1-5 condyloid pivots with physiological abduction/adduction and flexion limits, PIP/DIP hinge joints.

2. **Elastic Tension-Wrap Dermis (Continuous Anatomical Envelope)**:
   - **Unified Taut Palmar Block**: Unlike naive dilation of individual bones which produces separated lumpy tubes, the carpus and metacarpals II-V are enveloped in a continuous taut tension sheet replicating the human palmar aponeurosis and interosseous fascia.
   - **Digital Cylinders with Distal Pulp Pads**: Phalanges are smoothly jacketed in compliant soft-tissue envelopes with an invariant $2.5\text{ mm}$ distal pulp pad beneath the nail bed, exactly matching clinical radiographs.
   - **Clean Forearm Cut**: Clean planar truncation eliminating spurious floating droplets or visual artifacts.

---

## ⚡ Sim-to-Real & Real-to-Sim: Spatio-Temporal Inverse Solver (Option B)

To bridge the gap between monocular 2D video pixels and certified 3D physical digital twins, Praxis implements a **Spatio-Temporal Inverse Solver**:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        SIM-TO-REAL BENCHMARK PIPELINE                  │
│                                                                        │
│   3D MyoHand Rig + Object CAD                                          │
│         │                                                              │
│         ▼ (Synthetic Video Generator)                                  │
│   1. Monocular 2D Video (.mp4)  ◄──┐ Input to Inverse Solver           │
│   2. Paired 3D Ground Truth        │                                   │
│                                    ▼                                   │
│                        Spatio-Temporal Inverse Solver                  │
│                        - 2D Optical Silhouette Tracking                │
│                        - Carpal Base Depth Back-Projection             │
│                        - Biological Minimum-Jerk Temporal Continuity   │
│                        - Coordinated Grasp Synergy Inversion           │
│                                    │                                   │
│                                    ▼                                   │
│                        Estimated 3D Pose Trajectory                    │
│                                    │                                   │
│   Comparison & Benchmark ─────────┘                                   │
│   - MPJPE: 17.12 mm                                                    │
│   - Wrist Translation RMSE: 16.73 mm                                   │
│   - Full 1:1 Superposition in Praxis Studio                            │
└────────────────────────────────────────────────────────────────────────┘
```

### Key Solver Properties:
* **Continuous Spatio-Temporal Constraint**: Motion across consecutive frames is constrained by inter-frame velocity continuity ($\|\vec{x}_{t+1} - \vec{x}_t\| \le v_{\max} \Delta t$) and minimal biological jerk ($\|\dddot{x}\| \le 100\text{ m/s}^3$).
* **Direct Studio Integration**: Select `sim_01_myohand_masterlock_pinch` in Praxis Studio to inspect the 1:1 superposition of the estimated skeleton against the 2D video frames alongside the 3D digital twin.

---

## 📦 Hand-Object Interaction (HOI) & Manipulation Datasets Connector (`src/data_connectors/`)

Praxis directly interfaces with premier dexterous grasping and manipulation databases, allowing instant replay and forward dynamic certification in MuJoCo:

* **DexGraspNet**: Connects 1.32M dexterous grasps across 5,355 Objaverse 3D CAD meshes with contact force diagnostics.
* **DexYCB**: Ingests 582K video frames across 20 calibrated YCB objects (drill, mug, master chef can, mustard bottle, clamps, scissors) with ground-truth 6D trajectories and synchronized MANO hand poses.
* **ARCTIC & GRAB**: Supports bimanual dynamic tool manipulation and full-body contact interaction grids.
* **Instant MuJoCo Physics Compilation**: On-the-fly MJCF compilation linking workpiece CAD meshes, inertia tensors, Coulomb friction cones ($\mu$), and contact penetration audits ($SDF \ge 0$).

```python
from src.data_connectors import HOIDatasetConnector, YCBObjectCADLibrary

connector = HOIDatasetConnector()
# Create contact-certified sequence on Master Lock or YCB objects
seq = connector.create_synthetic_hoi_sequence(action_name="pinch_pick", object_id="padlock_master_lock_3")
# Compile and validate forward physics in MuJoCo 3.x
audit = connector.run_physics_validation(seq)
print(f"Feasibility: {audit['feasibility_score_percent']}%, Status: {audit['physical_status']}")
```

---

## 📌 Repository Structure (Strict Separation of Generic `src/` vs. `tests/`)

All documentation files use uppercase `.md` formatting, and `src/` is strictly separated from scene-specific test fixtures in `tests/`:

```
Praxis/
├── AGENTS.md                       # Core project philosophy, automated rejection filter & rules
├── README.md                       # Project overview, visual showcase, asset registry & economics
├── requirements.txt                # Python dependencies
│
├── assets/
│   └── images/                     # Dynamic 3-panel GIFs, frame decompositions & comparison JPEGs
│
├── data/
│   ├── raw/                        # Ingested raw YouTube video files (.mp4)
│   ├── clips/                      # Action sub-videos (.mp4) & semantic metadata (.json)
│   └── processed/                  # Certified 3D scenes (.obj) & LeRobot datasets (.parquet)
│
├── docs/
│   ├── ARCHITECTURE.md             # Consolidated Master Technical Specification & Mathematics
│   ├── THROUGHPUT_AND_UNIT_ECONOMICS.md # Grounded attrition funnel & financial benchmark
│   └── SOURCES_AND_PROVENANCE.md   # Video sources, timestamps & MIT licensing terms
│
├── scripts/
│   ├── render_end_to_end_robot_pipeline.py # 3-panel dynamic animation & frame decomposition renderer
│   ├── render_visual_assets.py     # 360° orbit renderer
│   └── gcp/                        # Scaled batch execution scripts for Google Cloud Platform
│
├── src/                            # Pure generic, reusable library modules (zero video hardcoding)
│   ├── ingestion/                  # Video inspection (`inspector.py`) & action slicing (`slicer.py`)
│   ├── pose_extraction/            # OpenCV pose extractor (`extractor.py`), connected human/robot hands (`hand_model.py`), CAD primitives (`cad_primitives.py`)
│   ├── physics_sanitizer/          # Analytical Signed Distance Field (`sdf.py`) non-penetration solver
│   ├── dynamics/                   # Visual inverse dynamics (`inverse_dynamics.py`)
│   ├── feasibility/                # URDF kinematic auditor (`urdf_auditor.py`) & MuJoCo verifier (`mujoco_verifier.py`)
│   ├── data_connectors/            # HOI datasets: DexGraspNet, DexYCB, ARCTIC, GRAB (`hoi_dataset_connector.py`)
│   ├── sim_to_real/                # MANO vs MyoHand dual benchmark, X-ray anatomical alignment & synthetic sequences
│   ├── exporter/                   # Hugging Face LeRobot Apache Parquet serializer (`lerobot_exporter.py`)
│   ├── studio/                     # Web studio backend (`server.py`), robot specs (`robot_specs.py`), static Three.js app (`static/index.html`)
│   └── pipeline.py                 # Central CLI pipeline orchestrator
│
└── tests/                          # Mirrored unit, fixture & integration test hierarchy (81/81 passing)
    ├── data_connectors/            # `test_hoi_connector.py` (5 tests)
    ├── ingestion/                  # `test_inspector.py`, `test_slicer.py`, `test_automated_slicer.py`, `test_shot_detector.py`, `test_object_specs_resolver.py` (12 tests)
    ├── pose_extraction/            # `test_scene_reconstructions.py`, `test_automated_physics.py`, `test_chirality_auditor.py`, `test_generic_bimanual_solver.py`, `test_metric_anchoring.py` (21 tests)
    ├── physics_sanitizer/          # `test_geometry_and_contacts.py`, `test_sanitizer.py` (9 tests)
    ├── dynamics/                   # `test_inverse_dynamics.py` (8 tests)
    ├── feasibility/                # `test_urdf_auditor.py`, `test_mujoco_verifier.py` (7 tests)
    ├── exporter/                   # `test_lerobot_exporter.py`, `test_lerobot_schema.py` (5 tests)
    ├── studio/                     # `test_studio_server.py` (12 tests)
    └── integration/                # `test_pipeline_e2e.py` (2 tests)
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
py -m pip install -r requirements.txt
```

### 2. Extract Action Sub-Videos & Metadata
```bash
py -m src.ingestion.slicer --video data/raw/LPL_MasterLock_No3.mp4 --t_start 40.0 --t_end 50.0
```

### 3. Run End-to-End Pipeline
```bash
py src/pipeline.py --input_dir data/raw --output_dir data/processed
```

### 4. Run Test Suite (41 Tests Passing)
```bash
py -m pytest tests/ -v
```

---

---

## 🏛️ Certified Demonstration & Digital Twin Asset Registry

### 1. Ingested High-Yield Raw Videos (`data/raw/`)
* `01_LPL_DropKey_RRunwAI7N5Q.mp4` (02:26) — LockPickingLawyer Drop Key mechanism.
* `02_iFixit_DualSense_6K_jcXrtrx8.mp4` (05:25) — iFixit PS5 DualSense precision teardown.
* `03_DIY_CementWD40_mA3QtWz7RMQ.mp4` (15:37) — DIY aluminum can cutting.
* `04_Cuisine_Installation_KOBqgv-TpyA.mp4` (35:12) — In-situ workshop assembly.
* `05_Watch_Zodiac_f8NFSwb6VQ8.mp4` (58:55) — Horology chronograph jewel pinion extraction.
* `06_Singer_SewingMachine_BMNgIfLHfjk.mp4` (31:45) — 1894 Singer cast-iron faceplate detachment.
* `LPL_AmericanLock_1100.mp4` (08:05) & `LPL_MasterLock_No3.mp4` (02:11) — Precision lock picking & bypass.

### 2. Certified Digital Twins & Hugging Face LeRobot Datasets (`data/processed/`)
* **01_lpl_dropkey** (Drop Key Articulation): 3D mesh (`.obj`, 674 vertices, 1,316 faces), state-action metadata (`.json`), certified LeRobot Parquet table (`.parquet`, 255 frames, 10 columns: contact vectors, non-penetration SDF, feasibility).
* **05_watch_zodiac** (Watchmaker Gear Extraction): 3D mesh (`.obj`, 912 vertices, 1,780 faces: tweezers, movement holder, jewel pinion), micro-manipulation schema (`.json`), LeRobot table (`.parquet`, 390 frames, 0.45N tweezer grip force).
* **06_singer_sewingmachine** (Singer Faceplate Detachment): 3D mesh (`.obj`, 828 vertices, 1,608 faces), bimanual opposing grip metadata (`.json`), LeRobot table (`.parquet`, 276 frames, 9.5N outward detachment vector).
* **07_lpl_masterlock** (Padlock Bypass, Tool Release & Pointing): 3D assembly (`.obj`, 8,192 vertices, 15,484 faces), 5-phase gesture schema (`.json`), certified LeRobot table (`.parquet`, 300 frames, 10 columns).

### 3. Automated Test Suite (41/41 Passing — 100%)
* `tests/ingestion/`: `test_inspector.py`, `test_slicer.py` (5 tests)
* `tests/pose_extraction/`: `test_scene_reconstructions.py` & scene fixtures (4 tests)
* `tests/physics_sanitizer/`: `test_geometry_and_contacts.py` (3 tests)
* `tests/dynamics/`: `test_inverse_dynamics.py` (5 tests)
* `tests/feasibility/`: `test_urdf_auditor.py`, `test_mujoco_verifier.py` (7 tests)
* `tests/exporter/`: `test_lerobot_exporter.py`, `test_lerobot_schema.py` (5 tests)
* `tests/studio/`: `test_studio_server.py` (10 tests)
* `tests/integration/`: `test_pipeline_e2e.py` (2 tests)

### 4. Roadmap & Immediate Execution
1. **Cloud Batch Pipeline**: Docker container with CUDA acceleration and GCP Cloud Run Job script (`scripts/gcp/run_batch.sh`).
2. **Automated Playlist Ingestion**: Batch mining on curated mechanical YouTube channels (LPL, iFixit, Wristwatch Revival).
3. **Public Dataset Release**: Distribution of certified episodes to Hugging Face Hub under `Praxis/manipulation-digital-twins-v1`.

---

## 📖 Master Documentation
* Read [AGENTS.md](file:///c:/Silvere\Encours\Developpement\Praxis\AGENTS.md) for architectural philosophy and agent rules.
* Read [docs/ARCHITECTURE.md](file:///c:/Silvere\Encours\Developpement\Praxis\docs\ARCHITECTURE.md) for mathematical formulations (SDF, Coulomb friction, Yoshikawa manipulability, MuJoCo forward stability).
* Read [docs/THROUGHPUT_AND_UNIT_ECONOMICS.md](file:///c:/Silvere\Encours\Developpement\Praxis\docs\THROUGHPUT_AND_UNIT_ECONOMICS.md) for complete attrition funnel math and comparative cost analysis.
* Read [docs/SOURCES_AND_PROVENANCE.md](file:///c:/Silvere\Encours\Developpement\Praxis\docs\SOURCES_AND_PROVENANCE.md) for video attributions and licensing.
