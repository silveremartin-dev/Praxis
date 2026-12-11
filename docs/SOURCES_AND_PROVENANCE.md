# Sources, Provenance & External Materials

This document provides attribution, provenance records, and licensing references for all external video streams, datasets, 3D foundation models, and libraries used by Praxis.

---

## 1. Curated YouTube Video Corpus (`data/youtube_curated_sources.json`)

All video streams ingested into Praxis are public tabletop manipulation demonstrations on YouTube. They remain the intellectual property of their original creators; Praxis extracts purely kinematic trajectories, metric 3D geometry, and physical dynamics metadata under research and data-engineering use.

| Source ID | Channel / Category | YouTube URL | Workpiece | Verified Metric Dims (mm) | Mass (g) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `lpl_dropkey_cylinder` | LockPickingLawyer | [youtu.be/RRunwAI7N5Q](https://www.youtube.com/watch?v=RRunwAI7N5Q) | Drop Key Rim Cylinder | `35 × 35 × 42` | `47 g` |
| `lpl_masterlock_no3` | LockPickingLawyer | [youtu.be/uOO8yA2eU7M](https://www.youtube.com/watch?v=uOO8yA2eU7M) | Master Lock No. 3 Padlock | `40 × 22 × 50` | `195 g` |
| `lpl_abus_80ti40` | LockPickingLawyer | [youtu.be/ayh9W1xz8EE](https://www.youtube.com/watch?v=ayh9W1xz8EE) | Abus 80TI/40 Titalium Padlock | `40 × 20 × 48` | `175 g` |
| `lpl_american_lock_1100` | LockPickingLawyer | [youtu.be/StZCIDBKI-A](https://www.youtube.com/watch?v=StZCIDBKI-A) | American Lock 1100 Padlock | `44 × 19 × 45` | `140 g` |
| `ifixit_dualsense_teardown` | iFixit | [youtu.be/6K_jcXrtrx8](https://www.youtube.com/watch?v=6K_jcXrtrx8) | PS5 DualSense Controller | `160 × 66 × 106` | `280 g` |
| `diy_rigid_containers` | Creative DIY | [youtu.be/mA3QtWz7RMQ](https://www.youtube.com/watch?v=mA3QtWz7RMQ) | WD-40 Spray Can & Rigid Container | `66 × 66 × 200` | `380 g` |
| `pov_gan_rubiks_cube` | SpeedCube POV | [youtu.be/abSP6_MrS-M](https://www.youtube.com/watch?v=abSP6_MrS-M) | GAN 3x3 Speedcube | `56 × 56 × 56` | `74 g` |
| `ifixit_joycon_teardown` | Electronics Repair | [youtu.be/fTK4INVleko](https://www.youtube.com/watch?v=fTK4INVleko) | Nintendo Switch Joy-Con | `36 × 14 × 102` | `49 g` |
| `asmr_mechanical_keyboard` | Custom Keyboards | [youtu.be/oMihSMgndEQ](https://www.youtube.com/watch?v=oMihSMgndEQ) | Custom 75% Mechanical Keyboard | `315 × 140 × 32` | `980 g` |
| `victorinox_swiss_army_knife` | EDC Tabletop | [youtu.be/KMZAdG07tCQ](https://www.youtube.com/watch?v=KMZAdG07tCQ) | Victorinox Swiss Army Knife | `91 × 26 × 18` | `82 g` |
| `bodum_pour_over_carafe` | Coffee Tabletop | [youtu.be/uIwm_mJ6HU8](https://www.youtube.com/watch?v=uIwm_mJ6HU8) | Bodum Pour-Over Glass Carafe | `120 × 120 × 215` | `410 g` |

---

## 2. Ground-Truth MoCap Benchmarks & Foundation Models

| Component | Source Project / Institution | License / Terms | Role in Praxis |
| :--- | :--- | :--- | :--- |
| **DexYCB Dataset** | NVIDIA / University of Washington (CVPR 2021) | CC-BY-NC 4.0 | 8-camera calibrated MoCap ground truth (2,936 sequences / 90,393 frames) for 3D lifter & ACT policy training. |
| **MANO Hand Model** | Max Planck Institute for Intelligent Systems | Research / Non-commercial | 21-joint 3D kinematic hand representation used by WiLoR and DexYCB. |
| **WiLoR (`wilor_mini`)** | Potamias et al. / `warmshao/WiLoR-mini` | Research / MIT | GPU ViT RGB-to-3D bimanual hand mesh recovery. |
| **SAM 2 (`ultralytics`)** | Meta AI / Ultralytics | Apache 2.0 / AGPL-3.0 | Prompted video object segmentation & mask propagation with negative hand prompts. |
| **GroundingDINO** | IDEA Research (`IDEA-Research/grounding-dino-tiny`) | Apache 2.0 | Open-vocabulary text-to-box object localization on keyframes. |
| **Hunyuan3D-2mini** | Tencent (`Tencent/Hunyuan3D-2`) | Tencent Open License | Level-2 360° generative Image-to-3D object mesh plugin. |
| **TripoSG** | VAST AI Research (`VAST-AI-Research/TripoSG`) | MIT | Level-2 360° rectified-flow Image-to-3D object mesh plugin. |
| **SF3D / TripoSR** | Stability AI (`stable-fast-3d` / `TripoSR`) | Stability Community / MIT | Level-2 fast 360° Image-to-3D object mesh plugin. |
| **LeRobot Format** | Hugging Face | Apache 2.0 | Standardized Apache Parquet / Arrow dataset schema for robot imitation learning. |

---

## 3. Core Software Libraries

* **`PyTorch`**: Neural network training and CUDA GPU inference (BSD-3-Clause).
* **`MuJoCo 3.x`**: Native forward physics simulation and contact dynamics verification (Apache 2.0).
* **`MediaPipe`**: CPU fallback 2D/3D hand landmark detection (Apache 2.0).
* **`OpenCV` (`opencv-python`)**: Frame I/O, optical flow, ORB features, and `solvePnPRansac` 6-DoF estimation (Apache 2.0).
* **`trimesh` & `scipy`**: 3D mesh processing, decimation, and analytical SDF computation (MIT / BSD-3-Clause).
* **`yt-dlp` & `imageio-ffmpeg`**: Video ingestion and embedded FFmpeg media slicing (Unlicense / LGPL).

---

## 4. Software License

The Praxis codebase, tools, and algorithms are released under the **MIT License**. See [`LICENSE`](../LICENSE) for complete terms.
