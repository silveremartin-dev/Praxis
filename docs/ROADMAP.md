# Praxis Roadmap — Optimization, Retraining & GPU Scaling

This document outlines the technical roadmap for evolving **Praxis** into a high-yield autonomous GPU engine converting uncalibrated YouTube videos into sub-15 mm, contact-certified Hugging Face LeRobot datasets.

---

## Stage 1 — Core Engine, 10× DexYCB Benchmark & Downstream Policy (Completed)

* **10× Multi-View DexYCB Ingestion**: 2,936 real monocular sequences (4 subjects × 8 calibrated cameras × 20 YCB objects, 90,393 frames).
* **7-Frame Temporal Bimanual 3D Lifter (`TemporalHandLifterNet`)**: **17.56 mm Root-Relative MPJPE Mean (14.06 mm Median)** across all 8 unseen camera viewpoints and **26.39 mm Absolute Median** on canonical test sequences.
* **Live Analytical SDF Non-Penetration Barrier & 5 Physical Laws**: **0.00 mm** hand-to-workpiece interpenetration, `LH ∩ RH = ∅` inter-hand separation, rigid bone lengths & joint limits, wrist angular velocity bounds (`≤ 10 rad/s`), solid tabletop support plane (rigid whole-hand lift, zero squashing), and Coulomb grasp contact snapping.
* **Mass LeRobot Parquet Export**: 2,936 episodes / 90,393 frames (`72.52 MB`) exported in `39.57 s`.
* **Downstream Robot Imitation Policy (`PraxisActionChunkingPolicy`, H=8)**: **15.68 mm** open-loop 1-step action error, **98.2%** closed-loop rollout stability, and **100.0%** MuJoCo 3.x forward physics stability.

---

## Stage 2 — Autonomous GPU Ingestion & Multi-Engine 3D Stack on Colab (Completed)

Packaged in [`notebooks/praxis_youtube_ingestion_gpu.ipynb`](../notebooks/praxis_youtube_ingestion_gpu.ipynb) (video extraction) and [`notebooks/praxis_train_solver_gpu.ipynb`](../notebooks/praxis_train_solver_gpu.ipynb) (dedicated GPU training), driven by [`data/youtube_curated_sources.json`](../data/youtube_curated_sources.json):

1. **WiLoR GPU RGB-to-3D Hand Mesh Solver (`src/pose_extraction/wilor_hand_solver.py`)**:
   * Proven live on Colab T4 with calibrated metric PnP translation, adult palm scale anchoring (`86 mm`), and the 4 strict first-person POV laws (chirality, non-superposition, anti-teleportation, occlusion gap bridging).
2. **Grounded-SAM-2 + 3-Engine 360° 3D Object Plugin Registry (`src/pose_extraction/object_3d_plugins.py`)**:
   * **GroundingDINO** + **SAM 2** with negative hand prompts (`label=0`).
   * **3 selectable 360° GPU plugins** exported side-by-side (`OBJECT_3D_PLUGIN = 'all'`) and switchable live in Praxis Studio: **`Hunyuan3D-2mini`**, **`TripoSG`**, and **`SF3D / TripoSR`**, auto-decimated to `≤ 20,000` triangles with clean photo textures.
3. **Rigid 6-DoF Object Tracking (`src/pose_extraction/object_6dof_tracker.py`)**:
   * Plugin registry supporting `FoundationPose`, `BundleSDF`, and built-in 3-axis `ORB + cv2.solvePnPRansac` SE(3) tracking.
4. **Persistent Drive Model Cache & Dirty-Flag Clip Cache**:
   * Model weights (`~10 GB`) persisted in `MyDrive/Praxis_Model_Cache/` (downloaded once, reused across sessions).
   * Per-clip SHA-256 `pipeline_fingerprint` cache in `MyDrive/Praxis_Cache/clips/` with automatic `dirty=True` invalidation on any code, plugin, or video change, plus `OUTDATED` flagging in Praxis Studio.

---

## Stage 3 — Multi-Object (Workpiece + Tool) & Multi-Dataset Retraining Flywheel (Active)

1. **Dual-Object & Multi-Object Tracking (Primary Workpiece + Secondary Hand Tools / Containers)**:
   * Extend `Grounded-SAM-2` + 3D reconstruction to jointly track both the primary workpiece (e.g. padlock / controller) and secondary hand-held tools or containers (e.g. screwdriver / tension wrench / pick) with inter-object contact constraints and unified depth anchoring (eliminating 15–45 cm hand-to-object 3D separation).
2. **100% Local / Zero-API-Key Visual Object Recognition Extensions**:
   * Add local open-source VLM/vision providers to `src/dynamics/visual_object_identifier.py` so object identification requires **zero external accounts or API keys**:
     - **Ollama Local Provider** (`qwen2.5vl` / `llama3.2-vision` running locally on CPU/GPU).
     - **Hugging Face Open-Source GPU Provider** (`Qwen2.5-VL`, `Florence-2`, or `SigLIP` running directly inside the Colab GPU ingestion notebook).
     - **Free Structured Web Grounding** via Wikidata / Wikipedia REST APIs (no API key) to retrieve manufacturer mass (g), dimensions (mm), and material density.
3. **Multi-Dataset MoCap Expansion (`3,000 → 15,000+` Sequences)**:
   * Combine **DexYCB** (full 10 subjects × 8 cameras) + **HO3D-v3** + **OakInk** (affordance-labeled grasps) + **ARCTIC** (bimanual articulated objects).
3. **Synthetic Focal-Length & Camera-Intrinsics Augmentation**:
   * Randomly perturb virtual focal lengths (`fx, fy ∈ [0.6×, 1.8×]`) during training for zero-shot generalization across arbitrary YouTube camera lenses.
4. **Pseudo-Labeled YouTube Self-Training Loop**:
   * Feed high-confidence Yield-Filter-certified (`score ≥ 0.85`, `SDF = 0.0 mm`, MuJoCo-stable) YouTube clips reconstructed by WiLoR + 6-DoF tracking back into the training corpus.

---

## Stage 4 — Cloud Production Scaling & Real-Robot Policy Transfer (Planned)

1. **Containerized Spot GPU Batch Workers (GCP L4 / A10G)**:
   * Target **45–65 certified episodes/hour** at **\$0.15–\$0.30 per certified demonstration** (see [`docs/THROUGHPUT_AND_UNIT_ECONOMICS.md`](THROUGHPUT_AND_UNIT_ECONOMICS.md)).
2. **Foundation Robot Policy Benchmarking**:
   * Train **ACT** / **Diffusion Policy** / **Pi-0** on mixed DexYCB + certified YouTube LeRobot Parquet datasets and benchmark zero-shot manipulation success rates in MuJoCo for **Unitree H1**, **Tesla Optimus**, and **ALOHA**.
