# Praxis: Video-to-Physical-Digital-Twin (V2PDT)

[![Open YouTube Ingestion in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/silveremartin-dev/Praxis/blob/main/notebooks/praxis_youtube_ingestion_gpu.ipynb)
[![Open Solver Training in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/silveremartin-dev/Praxis/blob/main/notebooks/praxis_train_solver_gpu.ipynb)

Automated data-engineering engine transforming monocular in-the-wild web videos (YouTube) into collision-free, contact-certified 3D physical digital twins, semantic gesture task graphs, and Hugging Face **LeRobot** datasets for humanoid robot manipulation.

---

## Live 1:1 Video-to-3D Hand & Object Superposition

Real-time frame-by-frame superposition of the **21-joint osteological hand skeleton + translucent dermis envelope** (LH & RH) and **3D perspective glass-cage object bounds** directly over raw YouTube video frames (`SDF >= 0.5 mm`, `0.00 mm` interpenetration):

![Praxis 1:1 Hand & Object Video Superposition](docs/images/praxis_hand_superposition.gif)

### Praxis Studio — Interactive 3-Pane 3D Digital Twin & Physics Laboratory

| Bimanual 2D Superposition + Synchronized 3D MANO Twin (`Victorinox`) | Multi-Object 3D Glass Cages & Live Physics States (`American Lock 1100`) |
| :---: | :---: |
| ![Praxis Studio — Victorinox Bimanual 3D](docs/images/praxis_studio_victorinox_3d.jpg) | ![Praxis Studio — American Lock Multi-Object](docs/images/praxis_studio_american_lock_multiobj.jpg) |

| Semantic Task Graph & Global **Skill Library (Gesteme Catalog)** | `Object Infos` — Interactive 3D Turntable Previews & Global Quarantine |
| :---: | :---: |
| ![Praxis Studio — Skill Library](docs/images/praxis_studio_skill_library.jpg) | ![Praxis Studio — Object Info 3D Previews](docs/images/praxis_studio_object_info.jpg) |

> [!IMPORTANT]
> ### Prime Directive: Frame-by-Frame Real-Time Hand Synchronization
> - **Biocompatible Metric Scale Grounding**: Adult human hand geometry (palm breadth $\approx 78\text{ mm}$, hand length $[150, 250]\text{ mm}$) calibrates monocular video pixels to metric millimeters without markers.
> - **Direct Video-Driven Kinematics**: Both Left Hand (LH) and Right Hand (RH) 3D poses follow true frame-by-frame pixel observations under strict first-person POV laws (spatial chirality, non-superposition, anti-teleportation spike filtering, and occlusion gap bridging).
> - **Automated Physical Grounding**: `PhysicalSpecResolver` resolves verified dimensions (mm), mass (g), material density, and friction from curated specs and live web lookups.
> - **1:1 Video-to-3D Superposition Mode**: Direct HTML5 Canvas overlay of the 21-joint skeleton and workpiece bounding box over video frames to visually verify alignment.

---

## End-to-End GPU Architecture

Praxis executes a modular, zero-hardcoding pipeline runnable locally (CPU) or at scale on Google Colab GPU (`notebooks/praxis_youtube_ingestion_gpu.ipynb`):

1. **0-Cut Auto-Slicing & Stage 0A GPU Short-Circuit (`src/ingestion/automated_slicer.py`, `input_validator.py`)**: Slices raw videos into continuous single-shot clips (`±0.15 s` boundary trim, strict `0.5 s` cut detection) and validates 5 intake gates (`continuous_shot`, `hands_present`, `object_manipulated`, `hand_scale_framing`, `front_view_pov`). Clips failing Stage 0A are immediately quarantined before any GPU work runs.
2. **RGB-to-3D Bimanual Hand Solver & Decoupled Hand Cache (`src/pose_extraction/wilor_hand_solver.py`, `monocular_hand_solver.py`, `--reuse-hands`)**:
   - **WiLoR GPU** ViT 3D hand mesh solver (778-vertex watertight MANO mesh + 21 joints) with calibrated metric PnP perspective translation and adult palm scale anchoring (`86 mm`), paired with **MediaPipe + 7-frame `TemporalHandLifterNet`** CPU fallback.
   - Supports **`--reuse-hands` / `REUSE_HANDS_CACHE`** to reuse cached hand trajectories (`0 s` GPU on hands) when iterating on 3D object reconstruction.
3. **Dedicated 3D Object Solver via [`Opsis`](https://github.com/silveremartin-dev/Opsis) (Zero Code Duplication)**:
   - Praxis delegates all visual object discovery, VLM identification, metric scale arbitration, and 3D mesh reconstruction directly to the standalone **`opsis`** Python package (`pip install git+https://github.com/silveremartin-dev/Opsis.git`).
   - **Stage 1 (Full-Clip Multi-Object Discovery)**: Periodically scans the entire clip with hand-skin subtraction to discover all manipulated and static objects (including mid-clip entrants) with exact `[frame_appear, frame_disappear]` lifecycles.
   - **Stage 2 (Multi-Angle Unoccluded Crop Harvester)**: Scores every observation by `area × (1 − hand_overlap) × sharpness` and greedily harvests 4–6 viewpoint-diverse RGBA crops as the object rotates in-hand.
   - **Stage 3 (VLM Grounding + Hand-Ruler Metric Arbitrator + Multi-View Baking)**: Identifies objects via **Florence-2 + Gemini Vision** + web physical grounding, arbitrates metric scale against the 86 mm adult palm ruler, reconstructs 360° meshes (**`Hunyuan3D-2mini`**, `SF3D` fallback), and bakes a 3×2 multi-view photographic texture atlas across all 6 canonical face directions.
   - **Stage 4 (Lifecycle-Gated SDF Barrier)**: Enforces `SDF >= 0.5 mm` strictly against objects active on frame `t`, preventing phantom-object finger repulsion when objects enter or exit mid-clip.
4. **Grasp-Coupled 6-DoF & Dynamic Multi-Object Scene Registry (`src/physics_sanitizer/kinematic_physics_constraints.py`, `src/dynamics/scene_object_registry.py`, `visual_object_identifier.py`)**:
   - Enforces `<= 1 active object per hand` and rigid grasp attachment (`T_obj(t) = T_hand(t) · T_offset`) so objects move in phase with the grasping hand and stay locked when released.
   - Tracks multi-object lifecycles (`t_appear`, `t_disappear`, `held_by`, `role`, `function`, `mass_g`, `dims_mm`, `min_grip_force_n`) with pluggable **Gemini Vision / Google Vision / SerpApi Google Lens** + web physical grounding.
5. **Rigid Whole-Hand SDF Barrier & Physical Laws (`src/physics_sanitizer/`)**:
   - Rigid bone-length & joint-limit invariance (`0.00 mm` bone stretching), wrist angular velocity bounds ($\le 10\text{ rad/s}$), solid tabletop support plane, analytical **Rigid SDF Non-Penetration Barrier** ($\text{SDF} \ge 0.5\text{ mm}$), and inter-hand separation ($\text{LH} \cap \text{RH} = \emptyset$, $\ge 8\text{ mm}$).
6. **Semantic Task Graph & Global Skill Library (`src/semantics/task_graph_extractor.py`, `skill_library.py`)**:
   - Segments every clip along real physical contact transitions (`RESTING_ON_SUPPORT` ↔ `HELD_LH / HELD_RH / HELD_BIMANUAL` ↔ `NESTED_IN_CONTAINER`) and enriches each step via 1-call **Gemini Vision** storyboard analysis into canonical manipulation primitives (*gestemes*: `pick_up`, `place_on`, `slide_open`, `extract_from`, `insert_into`, `turn_twist`, `unscrew`, `pry_open`, etc.) with preconditions/postconditions stored directly in scene metadata and aggregated cross-video in `data/skill_library/catalog.json` (`/api/skill-library`).
7. **4-Gate Output Quality Filter, Quarantine & Incremental Colab Drive Sync (`src/feasibility/yield_filter.py`, `scripts/run_youtube_e2e_pipeline.py`)**:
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

## Headless Batch Factory CLI (`scripts/praxis_cli.py`)

While **Praxis Studio** is a human inspection laboratory, **`scripts/praxis_cli.py`** is the production headless CLI designed to process anywhere from 1 to **10,000+ YouTube URLs** in parallel (`xargs`, GNU parallel, Slurm, Colab, Ray), emitting one atomic, self-contained **Hugging Face LeRobot `.parquet`** file per certified clip (plus an append-only `manifest.jsonl` audit log and automatic resume):

```bash
# 1. Single YouTube URL -> per-clip certified LeRobot Parquet(s)
python scripts/praxis_cli.py process "https://www.youtube.com/watch?v=RRunwAI7N5Q" --out-dir ./parquets

# 2. Batch file of 10,000 YouTube URLs (one URL per line, GPU WiLoR + SAM-2)
python scripts/praxis_cli.py process --url-file urls.txt --out-dir ./parquets --use-wilor --use-sam2

# 3. Object-only re-run reusing cached hand trajectories (0s GPU on hands)
python scripts/praxis_cli.py process --mp4 data/clips/yt_RRunwAI7N5Q_shot2_36s_73s.mp4 --out-dir ./parquets --use-sam2 --reuse-hands

# 4. Consolidate any directory of per-clip *.parquet files into one unified LeRobot dataset
python scripts/praxis_cli.py merge ./parquets --out ./merged_lerobot_dataset
```

---

## Praxis Studio — Interactive 3D Human Laboratory & Physics Verifier

Praxis Studio provides side-by-side synchronized video playback, 1:1 2D/3D skeleton superposition, centered Three.js 3D digital twin inspection (`MANO Mesh`, real-time glowing fingertip-to-object contacts), a dedicated **`Object Info`** tab with live 360° rotating 3D previews (inline + hover popup), a global header **`Quarantine`** dropdown, live 3D object engine comparison (`Hunyuan3D` / `TripoSG` / `SF3D` / `CAD`), robot hand retargeting (**Unitree H1**, **Tesla Optimus**, **ALOHA**, **Franka Panda**), and native **MuJoCo 3.x** forward physics verification.

### Multi-Clip 1:1 Superposition Contact Sheet

![1:1 Video-to-3D Superposition on YouTube Clips](docs/images/youtube_superposition_showcase.png)

### Launch Praxis Studio & Download Full 20-Clip Demo Corpus

* **Instant 3-Clip Showcase (included in Git)**: A fresh `git clone` already contains **3 ready-to-play clips** (*PS5 DualSense Edge*, *Victorinox Club Knife*, *American Lock 1100*) with bimanual hand/object trajectories and textured 3D meshes so Praxis Studio launches immediately with zero setup.
* **Full 20-Clip YouTube Corpus (GitHub Release [`v1.0-demo-corpus`](https://github.com/silveremartin-dev/Praxis/releases/tag/v1.0-demo-corpus), `316.0 MB`)**: Download and extract all 20 YouTube manipulation clips, bimanual 3D trajectories, and textured 3D meshes in one command:
```bash
python scripts/download_demo_bundle.py
```
*(Optional flags: `--tag v1.0-demo-corpus`, `--dest <folder>`)*

* **Start Praxis Studio**:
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
│   ├── praxis_cli.py                       # Headless batch factory CLI (YouTube URL / 10k-file -> per-clip Parquet + merge)
│   ├── run_youtube_e2e_pipeline.py         # End-to-end YouTube -> 3D twin pipeline with dirty-flag & --reuse-hands cache
│   ├── export_lerobot_dataset.py           # Hugging Face LeRobot Parquet exporter
│   ├── train_temporal_lifter_10x.py        # 7-frame TemporalHandLifterNet trainer
│   ├── train_lerobot_policy.py             # Action Chunking Policy (ACT) trainer & MuJoCo evaluator
│   └── ingest_dexycb_10x_multiview.py      # 10x multi-view DexYCB shard builder
│
├── src/                                    # Generic, reusable engine modules (zero video hardcoding)
│   ├── ingestion/                          # Automated 0-cut video slicer & 5-gate input validator
│   ├── pose_extraction/                    # WiLoR GPU, Temporal Lifter, Dedicated 3D Object Solver, Grounded-SAM-2, 3D plugins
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
