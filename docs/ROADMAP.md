# Praxis Roadmap — Optimization, Retraining & V2→V3 Production Scaling

This document outlines the technical roadmap to evolve **Praxis** from its verified **V1 CPU Baseline** (10× multi-view DexYCB + YouTube E2E proof-of-concept) into a high-yield **V2/V3 GPU Production Engine** capable of converting thousands of uncalibrated YouTube videos into sub-15 mm, contact-certified Hugging Face LeRobot datasets.

---

## Phase 1 — V1 Core Engine & 10× Multi-View Baseline (✅ Completed)

* **10× Multi-View DexYCB Ingestion**: 2,936 real monocular sequences (4 subjects × 8 calibrated cameras × 20 YCB objects, 90,393 frames).
* **7-Frame Temporal Bimanual 3D Lifter (`TemporalHandLifterNet`)**: Achieves **17.56 mm Root-Relative MPJPE Mean (14.06 mm Median)** across all 8 unseen camera viewpoints and **26.39 mm Absolute Median** on canonical test sequences.
* **Live Analytical SDF Non-Penetration Barrier**: Guarantees **0.00 mm** hand-to-workpiece interpenetration online during solver inference.
* **Automated Computational Yield Filter**: Deterministic gating via `CameraStability × PenetrationConstraint × URDFFeasibility` (zero human review).
* **Mass LeRobot Parquet Export**: 2,936 episodes / 90,393 frames (`72.52 MB`) exported in `39.57 s`.
* **Praxis Studio**: Interactive 100% English 3D inspection studio with live robot hand retargeting (Unitree H1, Tesla Optimus, Franka Panda, ALOHA ViperX) and MuJoCo 3.x forward dynamics.

---

## Phase 2 — V2 GPU Pipeline on Google Colab (🚧 Active)

All V2 GPU workflows are packaged in [`notebooks/praxis_v2_colab_gpu.ipynb`](../notebooks/praxis_v2_colab_gpu.ipynb) and driven by the curated tabletop manifest [`data/youtube_curated_sources.json`](../data/youtube_curated_sources.json):

1. **Curated Batch YouTube Ingestion**:
   * Process curated fixed-camera, bare-hand tabletop manipulation videos (padlocks, cylinders, precision tools, rigid containers) automatically in batch mode without manual URL entry.
2. **Multi-Frame Object Segmentation & 3D `.obj` Reconstruction (GPU)**:
   * Segment the manipulated object across keyframes (`rembg` / **SAM 2**) to strip background and occluding fingers.
   * Reconstruct a metric 3D `.obj` CAD mesh scaled to physical millimeter dimensions using **TripoSR** (or multi-view **VGGT / InstantMesh** as the object rotates in-hand).
3. **Visual 6-DoF Object Tracking (FoundationPose)**:
   * Replace grasp-anchored 6-DoF proxy tracking on YouTube with **FoundationPose** (model-based mode) tracking the reconstructed `.obj` directly against video pixels at 30 fps — even during tool release or in-hand reorientation.
4. **RGB-to-3D Hand Mesh Upgrade (WiLoR / HaMeR)**:
   * Replace 2D-only MediaPipe landmarks with **WiLoR** (fast ViT-based RGB→3D hand mesh recovery without `detectron2`) fused with our `TemporalHandLifterNet` + SDF barrier to break below **< 15 mm Absolute 3D MPJPE** and eliminate occlusion outliers (`> 100 mm`).

---

## Phase 3 — Retraining Flywheel & Multi-Dataset Scaling (Planned)

To generalize reliably across arbitrary YouTube focal lengths, hand morphologies, and bimanual tool use, the `TemporalHandLifterNet` requires a structured retraining schedule:

1. **Multi-Dataset MoCap Expansion (`3,000 → 15,000+` Sequences)**:
   * Combine **DexYCB** (full 10 subjects × 8 cameras = 8,000 views) + **HO3D-v3** + **OakInk** (affordance-labeled grasps) + **ARCTIC** (bimanual articulated objects).
2. **Synthetic Focal-Length & Camera-Intrinsics Augmentation**:
   * During training, randomly perturb virtual focal length (`fx, fy ∈ [0.6×, 1.8×]`) and principal point offsets so the lifter becomes invariant to arbitrary YouTube smartphone/DSLR zoom levels.
3. **Pseudo-Labeled YouTube Self-Training Loop**:
   * Feed high-confidence, Yield-Filter-certified (`score ≥ 0.85`, `SDF = 0.0 mm`, MuJoCo-stable) YouTube clips reconstructed by the V2 GPU pipeline (WiLoR + FoundationPose) back into the training set as pseudo-labeled bimanual demonstrations.
4. **Architecture Upgrades for Retraining**:
   * Upgrade `TemporalHandLifterNet` from 7-frame TCN to a **15-frame Spatio-Temporal Transformer** with explicit **object-contact conditioning** (distance to workpiece surface) and **joint-angle physiological bounds** (zero hyperextension).
   * Add **bimanual cross-attention** between Left Hand (LH) and Right Hand (RH) tokens to enforce inter-hand non-collision (`LH ∩ RH = ∅`).

---

## Phase 4 — Cloud Production Scaling & Policy Evaluation (Planned)

1. **Spot GPU Batch Workers (GCP L4 / A10G)**:
   * Scale the Colab V2 notebook into containerized batch workers targeting **45–65 certified episodes/hour** at **$0.15–$0.30 per certified demonstration** (see [`docs/THROUGHPUT_AND_UNIT_ECONOMICS.md`](THROUGHPUT_AND_UNIT_ECONOMICS.md)).
2. **Downstream Robot Policy Validation**:
   * Train **ACT** / **Diffusion Policy** / **Pi-0** directly on exported Praxis LeRobot Parquet datasets (`frames.parquet`) and benchmark zero-shot manipulation success rates in MuJoCo simulation for **Unitree H1** and **ALOHA**.
