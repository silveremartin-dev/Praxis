# Reddit post — Praxis

## Suggested subreddits

- **r/robotics**: imitation learning, data-collection bottlenecks, physics-based rejection filters.
- **r/MachineLearning**: `[P]` tag — monocular 3D hand-object reconstruction & physical filtering of web video.
- **r/LeRobot** / Hugging Face community forum: LeRobot Parquet v2 export + ACT policy benchmarks.
- **r/computervision**: bimanual 3D hand lifting (WiLoR + temporal lifter), Grounded-SAM-2 + 360° mesh plugins.

---

**Title:** [P] Praxis: open-source pipeline turning monocular YouTube manipulation videos into physics-filtered 3D digital twins & LeRobot Parquet datasets (WiLoR, Grounded-SAM-2, Hunyuan3D/TripoSR, MuJoCo 3.x)

---

Hi all,

I've been building **Praxis** (MIT license), an automated **Video-to-Physical-Digital-Twin (V2PDT)** engine exploring how to mine real monocular web videos for humanoid robot manipulation data while automatically rejecting anything physically implausible.

### What is actually implemented & benchmarked today

1. **Automated Slicing + 5-Gate Input / 4-Gate Output Quality Filter & Quarantine**:
   - Checks continuous shots (0 cuts), hand presence, manipulated object edges/motion, framing scale, and front/tabletop POV before processing; audits 3D hand pose, object model integrity, SDF penetration (`<= 1.0 mm`), and robot URDF feasibility after processing. Rejected clips are quarantined and excluded from LeRobot exports.
2. **Bimanual 3D Hand Reconstruction (WiLoR GPU + 10× DexYCB Temporal Lifter)**:
   - Trained a 7-frame `TemporalHandLifterNet` on **2,936 multi-view DexYCB sequences (90,393 frames, 8 cameras)** with strict zero-leakage splits: **`17.56 mm` root-relative MPJPE** (`14.06 mm` median) and **`26.39 mm` absolute median** on unseen sequences.
   - On in-the-wild YouTube clips: WiLoR GPU with chirality-aware LH/RH tracking, bimanual 2D finger-touch depth coupling, and rigid whole-hand SDF projection (`0.00 mm` bone stretching, `0.00 mm` penetration, `LH ∩ RH = ∅`).
3. **Multi-Object Discovery, Grasp-Coupled 6-DoF & 360° 3D Meshes**:
   - Grounded-SAM-2 with dense hand/forearm negative prompts + static-background & skin-mask rejection, exporting side-by-side **`Hunyuan3D-2mini`**, **`SF3D / TripoSR`**, and **`TripoSG`** meshes on Colab GPU.
   - `enforce_grasp_coupled_6dof` rigidly attaches held objects to the grasping hand (`<= 1 object per hand`) so objects move in phase with the hand and stay locked when released.
   - `DynamicSceneObjectRegistry` + pluggable `VisualObjectIdentifier` (Gemini Vision / Google Vision / SerpApi / offline catalog) resolve per-object lifecycle (`t_appear → t_disappear`), function, weight (g), dimensions (mm), and min grip force (N).
4. **LeRobot Parquet Export, Downstream ACT Policy & MuJoCo 3.x Verification**:
   - Exports **2,936 episodes / 90,393 frames** (`70`-dim state, `63`-dim action) to LeRobot Parquet.
   - Trained `PraxisActionChunkingPolicy` (H=8) on the exported Parquet: **`15.68 mm`** step-1 error, **`98.2%`** closed-loop stability, and **`100.0%`** MuJoCo 3.x stability on DexYCB.
5. **Praxis Studio**: Three.js WebGL inspector with 1:1 2D/3D video superposition, live 3D mesh engine switcher, multi-object 3D rendering, live retargeting to **Unitree H1 / Tesla Optimus / ALOHA / Franka Panda**, and MuJoCo 3.x simulation. **68+ automated pytest tests.**

### Honest limitations & active work

- Bimanual 3D hand tracking on real YouTube clips is already surprisingly robust, **but in-the-wild 3D object segmentation & multi-object 6-DoF on dense scenes (5–6 objects, unboxing, heavy finger occlusion) is still the main bottleneck.**
- Policy + MuJoCo rollout benchmarks are verified on DexYCB; validating policies trained on *in-the-wild YouTube* clips in MuJoCo is our next milestone.
- Throughput/unit-economics estimates (`docs/THROUGHPUT_AND_UNIT_ECONOMICS.md`) remain a prospective model.

Repo: https://github.com/silveremartin-dev/Praxis

Critical feedback on multi-object 6-DoF tracking under heavy hand occlusion or zero-shot physical grounding is very welcome!

— Silvère Martin-Michiellot
