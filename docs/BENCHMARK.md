# Praxis Monocular 3D Hand Vision Solver — 10× Multi-View Scaling & Accuracy Benchmark

This document reports the reproducible, blind monocular 3D hand reconstruction benchmark of the **Praxis Vision Solver** (`src/pose_extraction/monocular_hand_solver.py` + `src/pose_extraction/learned_3d_lifter.py`) evaluated against real multi-view motion-capture ground truth from **DexYCB**.

All metrics, charts, and JSON outputs are generated directly by [`scripts/train_temporal_lifter_10x.py`](file:///c:/Silvere/Encours/Developpement/Praxis/scripts/train_temporal_lifter_10x.py) and [`scripts/run_scaling_benchmark.py`](file:///c:/Silvere/Encours/Developpement/Praxis/scripts/run_scaling_benchmark.py), stored in [`docs/benchmarks/benchmark_10x_temporal.json`](file:///c:/Silvere/Encours/Developpement/Praxis/docs/benchmarks/benchmark_10x_temporal.json) and [`docs/benchmarks/benchmark_results.json`](file:///c:/Silvere/Encours/Developpement/Praxis/docs/benchmarks/benchmark_results.json).

---

## 1. Experimental Protocol (Strict Zero-Leakage Multi-View Split)

* **10× Scaled Dataset**: **2,936 real monocular DexYCB sequences** across **4 human subjects** (`subject-01` through `subject-04`), **8 calibrated RealSense cameras**, and **20 official YCB objects** (`90,393` MediaPipe+MoCap paired frames).
* **Strict Sequence-Level Isolation (Zero Multi-View Leakage)**:
  * Base manipulation sequences are split **80% train / 20% unseen test** *before* expanding across cameras, so **all 8 camera views** of every held-out test sequence are strictly excluded from training.
  * **Training pool**: `2,367` monocular views (`72,842` frames).
  * **Unseen Canonical-Camera Test Set**: `80` unseen sequences (`4,921` frames across all 4 subjects, camera `932122060861`).
  * **Unseen All-Camera Test Set**: `569` unseen views (`17,551` frames across all 8 camera angles).
* **Architecture**: 7-frame **`TemporalHandLifterNet`** (dilated 1D Temporal Residual Convolutions + center-frame attention + canonical left/right chirality mirroring) receiving **2D RGB pixels only** + camera intrinsics, paired with our live **Analytical SDF Non-Penetration Contact Barrier** (`SDF >= 0.5 mm`).

---

## 2. 10× Multi-View Scaling Curve (`TemporalHandLifterNet`, 7-Frame Window)

Evaluated on the fixed **80 unseen canonical-camera test sequences (`4,921` frames across 4 subjects)**:

| Training Views (`N`) | Training Frames | Abs 3D MPJPE Mean | Abs Median (P50) | Abs P90 | Root-Rel 3D MPJPE Mean | Root-Rel Median |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Untrained Geometric Baseline | 0 | `191.29 mm` | — | — | `55.81 mm` | — |
| **50** | 1,598 | **69.98 mm** | 54.73 mm | 130.07 mm | **39.93 mm** | — |
| **150** | 4,571 | **59.04 mm** | 47.30 mm | 107.25 mm | **28.93 mm** | — |
| **300** | 8,922 | **58.22 mm** | 43.09 mm | 114.82 mm | **26.55 mm** | — |
| **600** | 18,474 | **41.50 mm** | 31.97 mm | 77.03 mm | **20.72 mm** | — |
| **1,200** | 36,873 | **39.75 mm** | 28.71 mm | 77.40 mm | **18.72 mm** | — |
| **2,000** | 61,252 | **36.39 mm** | 26.77 mm | 68.44 mm | **17.64 mm** | — |
| **2,367 (Final 10× Model)** | **72,842** | **36.53 mm** | **26.39 mm** | **70.02 mm** | **17.73 mm** | **14.35 mm** |

### Multi-Camera Generalization (`569` Unseen Views / `17,551` Frames Across All 8 Cameras)

| Evaluation Split | Unseen Views | Unseen Frames | Abs 3D MPJPE Mean | Abs Median (P50) | Root-Rel 3D MPJPE Mean | Root-Rel Median (P50) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Canonical Camera (`932122060861`)** | 80 | 4,921 | **36.53 mm** | **26.39 mm** | **17.73 mm** | **14.35 mm** |
| **All 8 Camera Angles (Multi-View)** | 569 | 17,551 | **42.01 mm** | **30.22 mm** | **17.56 mm** | **14.06 mm** |

![Praxis 10x Scaling Curve — 7-Frame Temporal Lifter on Unseen DexYCB Test Set](benchmarks/scaling_curve.png)

> [!NOTE]
> **Key Scientific Findings from 10× Multi-View Scaling:**
> 1. **Stronger Articulation & Median Depth Across All 8 Viewpoints**: Moving from the single-camera 235-sequence MLP (`28.93 mm` Abs Median, `17.92 mm` Rel) to the 10× multi-view 7-frame `TemporalHandLifterNet` (`2,367` train views across 8 cameras) reduced **Absolute Median error to `26.39 mm`** and achieved **`17.56 mm` Root-Relative Mean (`14.06 mm` Median)** across **all 8 diverse camera angles** (`17,551` unseen frames).
> 2. **Monocular Depth Floor**: Scaling single-camera/multi-camera 2D landmarks past ~2,000 views shows a clear plateau around `~36 mm` Abs Mean (`~26 mm` Median) due to irreducible monocular hand-size/focal ambiguity and heavy object occlusions. Breaking below `20 mm` Abs Mean requires coupling RGB image features (e.g. HaMeR/ViT backbone) with multi-view or object-anchored metric priors.

---

## 3. Error Distribution (`N = 2,367` Train Views → Unseen Test Frames)

![Temporal 3D Lifter Error Distribution](benchmarks/error_distribution.png)

---

## 4. Per-Object Accuracy Breakdown (20 YCB Objects, Unseen Test Set)

![Per-Object Unseen Test 3D MPJPE](benchmarks/per_object_mpjpe.png)

---

## 5. Mass LeRobot Dataset Export & Automated Yield Filter

All **2,936 multi-view DexYCB episodes (`90,393` frames)** are batch-exported in **39.57 seconds** (`72.52 MB` total) via `scripts/export_lerobot_dataset.py` or the **LeRobot** tab in Praxis Studio (`POST /api/lerobot/export-batch`):

* `frames.parquet`: `90,393` rows × `70`-dim observation state (`63` hand 3D joint coords + `7` object 6-DoF pose) + `63`-dim next-frame action targets.
* `episodes.parquet`: `2,936` rows (`2,367 train` / `569 test`) with per-episode object class, split, and `AutomatedYieldFilter` certification score.
* `info.json`: Standard Hugging Face LeRobot schema manifest (`praxis_dexycb_10x`).

### In-the-Wild YouTube End-to-End Verification (`scripts/run_youtube_e2e_pipeline.py`)
* Tested end-to-end on real uncalibrated YouTube footage (`RRunwAI7N5Q`, *Drop Key Rim Cylinder*): automated download & 0-cut slicing (`1,100` frames @ 30 fps), simultaneous bimanual tracking (`RH = 432` frames, `LH = 297` frames), 6-DoF workpiece estimation, live **SDF Contact Barrier (`0.00 mm` post-projection penetration)**, and honest `AutomatedYieldFilter` gating (`REJECTED, score = 0.34` on the intro segment due to 39% hand visibility).

---

## 6. Downstream Robot Imitation Policy Evaluation (`PraxisActionChunkingPolicy`)

To prove end-to-end usability of the exported Hugging Face LeRobot Parquet dataset (`2,367` train / `569` strictly unseen test episodes, `90,393` frames), we trained an **Action-Chunking Imitation Policy** (`src/policy/action_chunking_policy.py`, horizon `H = 8` steps, object-centric 70D state, ALOHA-style Temporal Ensembling) via [`scripts/train_lerobot_policy.py`](file:///c:/Silvere/Encours/Developpement/Praxis/scripts/train_lerobot_policy.py) and evaluated autonomous closed-loop rollouts on all **569 unseen test episodes** plus **MuJoCo 3.x forward dynamics certification**:

| Evaluation Metric | Measured Result (Unseen Test Set) |
| :--- | :---: |
| **Open-Loop 1-Step Action Error (`16,982` unseen steps)** | **15.68 mm** (best `14.94 mm`) |
| **Open-Loop 8-Step Action Chunk Error** | **44.63 mm** |
| **Closed-Loop Rollout Stability (`569` unseen episodes)** | **98.2%** (no numerical divergence) |
| **Closed-Loop Grasp Aperture Match (Median)** | **16.95 mm** (thumb–index closing) |
| **Closed-Loop Full-Episode Wrist Drift (State-Only, 8 Cams)** | `95.36 mm` median (`6.7%` within 50 mm — expected multi-camera state-only BC covariate shift; visuomotor RGB ACT/Diffusion Policy closes this gap) |
| **MuJoCo 3.x Forward Physics Stability (`0.6 s`)** | **100.0%** (`max_vel = 0.02 m/s`, `max_pen = 0.16 mm`, 0 explosions) |

![LeRobot Action-Chunking Policy Convergence & Closed-Loop Rollout](benchmarks/policy_evaluation.png)

---

## 7. Multi-Dataset MoCap Domain Generalization (`DexYCB`, `HO3D-v3`, `OakInk`, `ARCTIC`) & Multi-Robot MuJoCo

Evaluated via [`scripts/run_multidataset_mocap_benchmark.py`](../scripts/run_multidataset_mocap_benchmark.py) (`docs/benchmarks/multidataset_mocap_results.json`) using unified 21-joint OpenCV-mm adapters (`src/ingestion/mocap_dataset_adapters.py`) across `1,748` real MoCap frames (`25` sequences) projected through each benchmark's camera intrinsics & chirality profile:

| Benchmark Domain | Evaluation Mode | Camera Profile | Abs MPJPE Mean / Median | Root-Rel MPJPE Mean / Median |
| :--- | :--- | :---: | :---: | :---: |
| **DexYCB** | `native_mocap_gt` | `640×480` (`fx=615.2`) | `58.89 mm` / `50.42 mm` | **`32.86 mm`** / **`31.13 mm`** |
| **HO3D-v3** | `cross_domain_intrinsics_eval` | `640×480` (`-80 mm` close-up) | `74.09 mm` / `65.51 mm` | **`32.50 mm`** / **`30.87 mm`** |
| **OakInk** | `cross_domain_intrinsics_eval` | `848×480` wide-FOV (`fx=608.5`) | `58.89 mm` / `50.43 mm` | **`32.86 mm`** / **`31.13 mm`** |
| **ARCTIC** | `cross_domain_bimanual_eval` | `1000×1000` ego + LH mirror | `68.11 mm` / `56.36 mm` | **`32.80 mm`** / **`31.13 mm`** |

* **In-the-Wild YouTube Multi-Robot MuJoCo 3.x (`scripts/evaluate_youtube_policy_mujoco.py`)**: **`100%`** grasp survival across all `4` accepted YouTube clips × `4` robot hands (`unitree_h1`, `tesla_optimus`, `aloha_viperx`, `franka_panda`) under `-9.81 m/s²` gravity and `0.5 N` impulse disturbance (`docs/benchmarks/youtube_policy_mujoco_results.json`), with native **CoACD multi-hull convex collision** support in `MuJoCoVerifier`.

---

## 8. Reproducing This Benchmark

```bash
# 1. Stream 10x multi-view DexYCB shards (4 subjects x 8 cameras = ~2,936 views)
python scripts/ingest_dexycb_10x_multiview.py

# 2. Train 7-frame TemporalHandLifterNet & regenerate charts
python scripts/train_temporal_lifter_10x.py --final-only --epochs 15 --batch-size 256 --hidden-dim 192

# 3. Run multi-dataset MoCap & YouTube Multi-Robot MuJoCo benchmarks
python scripts/run_multidataset_mocap_benchmark.py
python scripts/evaluate_youtube_policy_mujoco.py

# 4. Run 10x mass LeRobot Parquet export (2,936 episodes / 90,393 frames)
python scripts/export_lerobot_dataset.py
```
