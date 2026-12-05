# Praxis Monocular 3D Hand Vision Solver — Scaling & Accuracy Benchmark

This document reports the reproducible, blind monocular 3D hand reconstruction benchmark of the **Praxis Vision Solver** (`src/pose_extraction/monocular_hand_solver.py` + `src/pose_extraction/learned_3d_lifter.py`) evaluated against real multi-view motion-capture ground truth from **DexYCB**.

All numbers, charts, and JSON outputs are generated directly by [`scripts/run_scaling_benchmark.py`](file:///c:/Silvere/Encours/Developpement/Praxis/scripts/run_scaling_benchmark.py) and stored in [`docs/benchmarks/benchmark_results.json`](file:///c:/Silvere/Encours/Developpement/Praxis/docs/benchmarks/benchmark_results.json).

---

## 1. Experimental Protocol (Strict Blind Evaluation)

* **Dataset**: **300 real DexYCB sequences** across 3 human subjects (`subject-01`, `subject-02`, `subject-03`) and 20 official YCB objects (`21,762` total frames, 30 fps H.264).
* **Strict Train / Unseen Test Split**:
  * **Training pool**: `235` sequences (`13,902` MediaPipe-detected frames) — never evaluated.
  * **Fixed held-out unseen test set**: **`62` unseen sequences (`3,939` frames)** — completely isolated from training and hyperparameter selection.
* **Blind Input Constraint**: At inference time, the solver receives **2D RGB video pixels only** (via MediaPipe `HandLandmarker`) plus camera intrinsics. It has **zero access** to 3D MoCap ground truth, depth maps, or object poses.
* **Metrics Reported**:
  * **Absolute 3D MPJPE (Camera Space, mm)**: Mean Euclidean distance across all 21 hand joints in camera coordinates (measures both 3D pose *and* monocular Z-depth estimation).
  * **Root-Relative 3D MPJPE (mm)**: Mean 3D joint error after aligning the wrist joint (`joint 0`) to ground truth (measures pure finger articulation and hand shape).
  * **Tail Statistics**: Median (P50), P90, P95, and Maximum frame error across all `3,939` unseen test frames.

---

## 2. Scaling Law Curve (Training Size vs. Unseen Test Error)

We trained the Residual MLP 3D Lifter from scratch at six training set sizes (`N = 10, 25, 50, 100, 150, 235` sequences) and evaluated each checkpoint on the exact same **62 unseen test sequences (`3,939` frames)**:

| Training Sequences (`N`) | Training Frames | Abs 3D MPJPE Mean | Abs Median (P50) | Abs P90 | Abs P95 | Abs Max (Outlier) | Root-Rel 3D MPJPE Mean | Root-Rel Median |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Untrained Heuristic Baseline | 0 | `191.29 mm` | — | — | — | — | `55.81 mm` | — |
| **10** | 541 | **78.16 mm** | 66.38 mm | 145.18 mm | 169.27 mm | 279.58 mm | **41.57 mm** | 39.43 mm |
| **25** | 1,423 | **58.74 mm** | 47.93 mm | 112.47 mm | 140.88 mm | 350.91 mm | **30.72 mm** | 28.40 mm |
| **50** | 2,765 | **50.11 mm** | 39.78 mm | 92.59 mm | 118.95 mm | 336.04 mm | **23.81 mm** | 21.58 mm |
| **100** | 5,791 | **43.50 mm** | 33.73 mm | 83.70 mm | 104.89 mm | 410.11 mm | **20.56 mm** | 17.78 mm |
| **150** | 8,817 | **40.80 mm** | 32.48 mm | 78.38 mm | 99.14 mm | 360.16 mm | **19.33 mm** | 16.82 mm |
| **235 (Current)** | **13,902** | **36.44 mm** | **28.93 mm** | **65.77 mm** | **85.68 mm** | **404.36 mm** | **17.92 mm** | **15.62 mm** |

![Scaling Curve — Training Sequences vs. Unseen Test 3D MPJPE](benchmarks/scaling_curve.png)

### Power-Law Extrapolation (`3,000` vs. `30,000` Sequences)

Fitting a power law $E(N) = a \cdot N^{-\alpha} + c$ to the empirical curve yields:

| Projected Training Scale | Projected Abs 3D MPJPE | Projected Root-Rel 3D MPJPE | Engineering Verdict |
| :---: | :---: | :---: | :--- |
| **500 sequences** (~30K frames) | ~32.0 mm | ~15.3 mm | Easy gain (ingest 2 more DexYCB subjects) |
| **1,000 sequences** (~60K frames) | ~28.5 mm | ~13.7 mm | Full DexYCB dataset (1,000 sequences, 10 subjects) |
| **3,000 sequences** (~180K frames) | ~24.1 mm | ~11.8 mm | Multi-dataset mix (DexYCB + HO3D + OakInk) |
| **30,000 sequences** (~1.8M frames) | ~18.3 mm | ~9.7 mm | Diminishing returns for single-frame MLP; requires temporal + contact architecture |

> [!NOTE]
> **Why scaling data alone has diminishing returns past ~3,000 sequences:**
> A single-frame 2D→3D MLP hits an irreducible **monocular depth ambiguity floor** (~18–22 mm Abs MPJPE) caused by hand-size variance across subjects and severe object occlusions (which explain the `404 mm` single-frame outlier spikes). Breaking below **15 mm Absolute MPJPE** requires three architectural upgrades rather than blindly scaling to 30,000 single frames:
> 1. **Temporal multi-frame window** (5–9 frame Transformer / TCN) to resolve occlusion spikes.
> 2. **Analytical SDF contact barrier** coupling the 3D hand to the 3D workpiece surface.
> 3. **Camera-focal normalization** across diverse focal lengths for zero-shot YouTube generalization.

---

## 3. Error Distribution & Outlier Analysis (`N = 235`, 3,939 Unseen Frames)

![Error Distribution Across 3,939 Unseen Test Frames](benchmarks/error_distribution.png)

* **50% of all unseen frames** have Absolute 3D error **$\le 28.93\text{ mm}$** and Root-Relative articulation error **$\le 15.62\text{ mm}$**.
* **90% of all unseen frames** have Absolute 3D error **$\le 65.77\text{ mm}$** and Root-Relative error **$\le 30.23\text{ mm}$**.
* **Max outliers (`150–404 mm`)** occur almost exclusively when the hand is heavily occluded behind large vertical objects (e.g., `021 Bleach Cleanser`, `019 Pitcher Base`, `002 Master Chef Can`) and MediaPipe swaps or collapses 2D keypoints for 1–3 frames.

---

## 4. Per-Object Accuracy Breakdown (20 YCB Objects, Unseen Test Set)

![Per-Object Unseen Test 3D MPJPE](benchmarks/per_object_mpjpe.png)

| YCB Object | Unseen Frames | Abs 3D MPJPE Mean | Abs Max Error | Root-Rel 3D MPJPE Mean |
| :--- | :---: | :---: | :---: | :---: |
| `040 Large Marker` | 201 | **25.1 mm** | 63.5 mm | **13.5 mm** |
| `011 Banana` | 166 | **26.9 mm** | 143.9 mm | **14.3 mm** |
| `008 Pudding Box` | 186 | **27.7 mm** | 105.9 mm | 18.0 mm |
| `061 Foam Brick` | 204 | **28.6 mm** | 80.1 mm | **13.9 mm** |
| `025 Mug` | 202 | **29.6 mm** | 131.2 mm | 20.0 mm |
| `004 Sugar Box` | 211 | **29.6 mm** | 78.3 mm | 18.5 mm |
| `009 Gelatin Box` | 207 | 31.7 mm | 78.4 mm | **13.0 mm** |
| `007 Tuna Fish Can` | 202 | 32.4 mm | 156.5 mm | **12.7 mm** |
| `037 Scissors` | 196 | 33.0 mm | 70.3 mm | **13.7 mm** |
| `005 Tomato Soup Can` | 199 | 34.2 mm | 157.9 mm | 17.0 mm |
| `052 Extra Large Clamp` | 181 | 35.1 mm | 83.5 mm | 18.5 mm |
| `036 Wood Block` | 177 | 37.3 mm | 127.9 mm | 21.7 mm |
| `021 Bleach Cleanser` | 254 | 37.4 mm | 404.4 mm | 20.3 mm |
| `003 Cracker Box` | 203 | 38.7 mm | 135.7 mm | 18.4 mm |
| `035 Power Drill` | 162 | 39.6 mm | 146.8 mm | 24.6 mm |
| `002 Master Chef Can` | 195 | 42.4 mm | 267.2 mm | 29.1 mm |
| `006 Mustard Bottle` | 175 | 43.6 mm | 189.5 mm | 20.2 mm |
| `024 Bowl` | 217 | 50.4 mm | 137.8 mm | 21.4 mm |
| `010 Potted Meat Can` | 256 | 51.4 mm | 159.8 mm | **12.7 mm** |
| `019 Pitcher Base` | 145 | 52.9 mm | 168.7 mm | 19.8 mm |

---

## 5. Mass LeRobot Dataset Export Readiness

All **300 DexYCB episodes (`21,762` frames)** are batch-exported in **12.24 seconds** (`20.7 MB` total) via `scripts/export_lerobot_dataset.py` or the **LeRobot** tab in Praxis Studio (`POST /api/lerobot/export-batch`):

* `frames.parquet`: `21,762` rows × `70`-dim observation state (`63` hand 3D joint coords + `7` object 6-DoF pose) + `63`-dim next-frame action targets.
* `episodes.parquet`: `300` rows (`238 train` / `62 test`) with per-episode metadata, object class, and solver MPJPE statistics.
* `info.json`: Standard Hugging Face LeRobot v2 schema manifest.

---

## 6. Reproducing This Benchmark

```bash
# 1. Run full scaling benchmark + regenerate all 3 charts
python scripts/run_scaling_benchmark.py

# 2. Run mass LeRobot Parquet export across all 300 sequences
python scripts/export_lerobot_dataset.py
```
