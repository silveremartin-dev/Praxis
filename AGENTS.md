# AGENTS.md — Developer & AI Agent Collaboration Directives for Praxis

## 🚨 0. PRIME DIRECTIVE: Frame-by-Frame Hand Synchronization Mandate

> [!IMPORTANT]
> **Praxis has ONE absolute operational mandate that overrides all others:**
> **Reliable, frame-by-frame 3D hand pose and trajectory synchronization extracted directly from video visual observations.**
>
> 1. **The Biocompatible Hand as Universal Metric Ruler**:
>    Human observers instantly calibrate any video by the size of human hands. An adult hand is an invariant physical quantity ($B_{\text{palm}} \approx 78\text{ mm}$, $L_{\text{hand}} \approx 184\text{ mm}$, strictly bounded between $150.0\text{ mm}$ and $250.0\text{ mm}$). All metric scales, object sizes, and distances MUST be anchored to this biological ruler.
> 2. **Frame-by-Frame Visual Grounding (Zero Hardcoding)**:
>    In every video frame, the 3D reconstructed hands (LH, RH) MUST follow the true pixel trajectory $(u_t, v_t)$ of the hands in the video. Static hardcoded coordinate offsets, identical copy-pasted masses, or sluggish frozen rigs are STRICTLY FORBIDDEN.
> 3. **Physical Object Properties from Volumetric Density**:
>    Workpieces and tools have distinct physical realities. Their dimensions are bounded by hand grasp affordances, and their masses ($m = V \times \rho$) must reflect actual object specifications (e.g. Master Lock $\approx 195\text{ g}$, Abus 80TI/40 $\approx 175\text{ g}$, Drop Key $\approx 47\text{ g}$), never clamped identical constants.
> 4. **1:1 Visual-to-3D Alignment & Superposition**:
>    When viewing the 3D digital twin alongside the video, the hands in 3D space MUST match the movements, approaches, tools, and gestures seen on screen in exact temporal and spatial synchrony. Praxis Studio must support an interactive 1:1 Video/3D Superposition Mode with normalized 2D screen projections ($u_t, v_t$) rendering the 21-joint skeleton and affordances directly over the video frames.
> 5. **Web Physical Grounding & Dual-Calibration Constraint**:
>    For every manipulated object in video demonstrations, the pipeline must query and resolve verified manufacturer physical specifications (model, dimensions in mm, mass in grams, material density $\rho$). These web-grounded physical priors cross-validate visual bounding boxes and anchor simulation physics alongside the universal biocompatible hand ruler.

---

## 🎯 1. Core Project Identity & Scope

**Praxis is an automated data-engineering engine that converts monocular in-the-wild videos (YouTube) into physically certified, collision-free 3D digital twins for humanoid robot manipulation.**

### The Core Problem:
Humanoid robotics suffers from a crippling **demonstration bottleneck**. Teleoperation (humans wearing VR headsets or body rigs) does not scale to internet-level volume. However, training policies directly on raw, uncalibrated web video pixels leads to severe failure modes:
1. **The Kinematic Illusion**: Monocular 3D tracking hallucinates finger penetration through rigid tool handles or floating meshes without contact.
2. **Missing Dynamics**: RGB video contains zero tactile feedback, motor torques, or contact friction.
3. **The Embodiment Gap**: Human hands with 27 DoF and flexible skin do not map 1:1 to rigid 3-to-6 DoF robot grippers.

### Praxis Solution & Boundary Principles:
* **IN SCOPE**:
  1. **Sub-video Action Slicing**: Slicing raw videos into clean sub-video MP4 clips containing continuous, uninterrupted hand manipulation sequences.
  2. **Semantic & Task Graph Metadata**: Extracting high-level structured intent ("what is the person doing?", pre-conditions, post-conditions, tool identity).
  3. **Joint Hand-Object 3D Reconstruction**: Using canonical CAD priors (Objaverse/primitives) with Signed Distance Field (SDF) penalties to strictly eliminate interpenetration and enforce physical contact.
  4. **Visual Inverse Dynamics**: Inferring object mass, inertia, and applied forces from full-body posture compensation and kinematic acceleration profiles.
  5. **Kinematic Feasibility Filtering**: Auditing demonstrations against target robot URDF joint/velocity limits to reject infeasible motions automatically.
  6. **Standardized Export**: Emitting verified datasets in Hugging Face **LeRobot** format (Parquet / Arrow / Rerun).
* **OUT OF SCOPE / STRICTLY REJECTED**:
  - Non-rigid deformable topological mutations in V1 (fluid pouring, chopping/cutting deformable food, cloth folding).
  - Unconstrained pixel-level generative video-to-video hallucination (no 2D diffusion models that warp geometry).
  - Retraining proprietary foundation robot policies from scratch locally; Praxis produces the **physical training fuel (datasets)**.

---

## ⚡ 2. The Computational & Yield Filter

Praxis operates under the principle that **YouTube is a noisy, near-infinite reservoir**. A low yield (e.g. 5%) is completely acceptable, provided that **filtering is 100% automated with zero human review required**:

$$\text{Filter Score} = \text{CameraStability} \times \text{PenetrationConstraint} \times \text{URDFFeasibility}$$

* **Rule of Automated Rejection**: Any extracted clip where the hand mesh penetrates an object surface by $> 1.0\text{ mm}$, or where the inverse kinematics solver fails on the target robot URDF, MUST be discarded immediately without human intervention.
* **The "Workpiece" Primacy Principle**: When extracting manipulation, **the tool and workpiece trajectory in 3D space is primary**; human finger joint positions are secondary proxies. Tool affordance trajectories are robot-agnostic.

---

## 🔄 3. Two-Tier Workflow Architecture & The Two-Phase Synthesis-to-Inversion Sequence

All AI agents and developers implementing features in Praxis must respect the sequential architecture:

### 3.1 The Two-Phase Pipeline: Forward Synthesis to Vision Inversion

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                   PHASE 1 : Forward Synthesis & Morphometric Calibration         │
│  Benchmark Ground Truth (HO3D, DexYCB, OakInk, GRAB) OR MuJoCo Simulation        │
│         │                                                                        │
│         ▼ (Kinematic Rig Calibration & Affordance-Driven Approach)               │
│  1. Joint-Length Morphometric Adaptation (Subject carpal/metacarpal/phalanges)  │
│  2. Natural Lateral Grasp Affordance (Lateral approach for vertical workpieces)  │
│  3. Multi-Phase Kinematics (Approach -> Pre-grasp -> Contact Wrap -> Lift)      │
│  4. Synthetic / Rendered RGB 2D Observation Video (.mp4)                         │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                   PHASE 2 : Vision Inverse Solver & Digital Twin Export          │
│  RGB 2D Video (The ONLY input available to the solver!)                          │
│         │                                                                        │
│         ▼ (Spatio-Temporal Optimization & Contact Sanitizer)                     │
│  1. Visual Feature Detection (Nails, skin creases, contact ambient occlusion)   │
│  2. Inverse Kinematics & 3D Object 6-DoF Fitting                                 │
│  3. Hard Non-Penetration Enforcement (SDF >= 0.0 mm, zero mesh collision)       │
│  4. 2D Screen Superposition (Recomputed green mesh & skeleton overlaid on video)│
│  5. Export to LeRobot (Parquet) & Studio Interactive 3D Digital Twin             │
└──────────────────────────────────────────────────────────────────────────────────┘
```

### 3.2 Lateral Approach & Human Grasp Invariants (Anti-Claw Mandate)
1. **Vertical Workpiece Lateral Entry**:
   Workpieces with upright vertical bodies (bottles, boxes, cans, pitchers, cylinders) MUST be approached **laterally from the flank** ($X$-lateral entry, glide $\Delta Z \le 10\text{ mm}$, near-horizontal wrist).
   > [!IMPORTANT]
   > **Strict Prohibition of Top-Down Claw Plunges**: Hands descending at $+45^\circ$ from the sky and closing limply around the cap or top edge of vertical objects are STRICTLY FORBIDDEN as biomechanically aberrant and physically ungrounded.
2. **True Anatomical Power Wrap & Prismatic Pinch**:
   - The palm faces the lateral flank of the workpiece.
   - The thumb establishes opposable abduction/adduction across one lateral surface.
   - Digits II-V wrap across the opposing lateral surface, forming a firm, positive bilateral clamp before any vertical lift is initiated.
   - Contact clearance must satisfy $SDF \ge 0.0\text{ mm}$ (strictly non-penetrating).
3. **Natural Pre-Grasp Hand Shaping**:
   During the approach phase ($t < 1.5\text{ s}$), fingers preshape to the workpiece aperture rather than hanging limp or snapping shut instantaneously.

### 3.3 The Ground-Truth MoCap Supervision & Benchmarking Flywheel

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│              STEP 1: 3D MoCap Gesture Sources (The Physical Teachers)             │
│  True 3D Motion Capture Data (GRAB Vicon, DexYCB 8-cam, OakInk affordances)      │
│  Exact 3D Coordinates: P_j^(MoCap)(t) in mm, T_workpiece(t), Contact binary      │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         │
                                         ▼ [Phase 1: Forward Camera Synthesis]
┌──────────────────────────────────────────────────────────────────────────────────┐
│              STEP 2: Monocular Video Reconstitution (.mp4)                       │
│  Calibrated Anatomical Hand (MyoHand with subject bone lengths) + CAD Workpiece  │
│  Produces RGB 2D Observation Video with lighting, occlusions, and contact shadows│
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         │
                                         ▼ [Phase 2: Vision Inverse Solver]
┌──────────────────────────────────────────────────────────────────────────────────┐
│              STEP 3: Monocular Vision Inversion & Digital Twin Extraction        │
│  Input: 2D Video Pixels ONLY (Monocular RGB, camera projection matrix)           │
│  Output: Reconstructed 3D Hand P_j(t) and Workpiece Pose T_workpiece(t)          │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         │
                                         ▼ [Supervision & Evaluation Loop]
┌──────────────────────────────────────────────────────────────────────────────────┐
│              STEP 4: MoCap-Supervised Calibration & Loss Minimization            │
│  1. 3D MoCap Error: L_MoCap = (1/21) * sum(||P_j - P_j^(MoCap)||^2) (MPJPE < 20mm)│
│  2. 2D Reprojection: L_2D = sum(||Pi(P_j) - p_j^(2D)||^2) (Silhouette IoU >= 90%)│
│  3. Hard Physics Barrier: SDF >= 0.0 mm (Zero mesh collision / penetration)      │
│  4. Sim-to-Real Transfer: Train solver on MoCap -> Deploy on uncalibrated YouTube│
└──────────────────────────────────────────────────────────────────────────────────┘
```

1. **The 3D MoCap Supervision Principle**:
   - Real-world manipulation is non-linear and suffers from severe monocular depth ambiguity.
   - Rather than relying on ungrounded 2D heuristics, Praxis uses certified 3D MoCap benchmarks (GRAB, DexYCB, OakInk, ARCTIC, HO3D) as **supervised ground-truth anchors**.
2. **The Forward-to-Inverse Closed Loop**:
   - In Step 1-2, genuine 3D MoCap trajectories drive the photorealistic rendering of monocular video demonstrations.
   - In Step 3-4, our inverse vision solver attempts to reconstruct the 3D twin using *only* the rendered 2D pixels.
   - The discrepancy between reconstructed 3D poses and the underlying MoCap ground truth forms a direct, differentiable loss function ($\mathcal{L}_{\text{total}}$).
3. **Generalization to In-The-Wild YouTube Videos**:
   - Once the solver is calibrated and trained against the multi-dataset MoCap flywheel, its spatial priors and contact constraints generalize seamlessly to raw, uncalibrated YouTube demonstration clips where no motion capture sensors exist.

---

## 📄 4. Technical Documentation Standard

* **Strict English Language Requirement**: ALL documentation (`README.md`, `docs/*.md`, `AGENTS.md`), code comments, docstrings, JSON schema definitions, and commit messages MUST be written strictly in English.
* **Traceable Grounding**: All metadata must explicitly reference the source video timestamp, frame index, and metric bounding dimensions in millimeters.
* **Standardized Formats**:
  - Sub-videos: H.264 MP4, 30 fps, preserved native aspect ratio.
  - 3D Geometries: Wavefront OBJ / GLTF with metric millimeter scale.
  - Datasets: Hugging Face LeRobot-compliant Apache Parquet / Arrow schemas.

---

## 🤖 5. Specialized Subagents & Modules

1. **`IngestionSlicer` (`src/ingestion/`)**:
   - Downloads videos and cuts physical manipulation sub-videos (`data/clips/`).
   - Produces structured metadata: action verbs, tools, workpiece, camera motion.
2. **`PoseMeshExtractor` (`src/pose_extraction/`)**:
   - Fits 3D hand poses (MANO) and tool bounding boxes across frames.
3. **`PhysicsSanitizer` (`src/physics_sanitizer/`)**:
   - Enforces $L_{\text{SDF}} \ge 0$ (no mesh collision) and snaps contact fingertips to affordance surfaces.
4. **`InverseDynamics` (`src/dynamics/`)**:
   - Evaluates acceleration curves and semantic priors to estimate object mass and required grip force.
5. **`URDFAuditor` (`src/feasibility/`)**:
   - Solves numerical IK against target robot configurations; computes feasibility score ($0-100\%$).
6. **`DatasetExporter` (`src/exporter/`)**:
   - Compiles trajectories into LeRobot-compatible Parquet files and visualizes them in Rerun.io.

---

## 🏗️ 6. Source & Test Separation Directives

* **Domain-Agnostic Generic `src/`**: All modules in `src/` (`src/ingestion/`, `src/pose_extraction/`, `src/physics_sanitizer/`, `src/dynamics/`, `src/feasibility/`, `src/exporter/`, `src/pipeline.py`) MUST remain 100% generic, reusable, and free of video-specific procedural hardcoding.
* **Mirrored `tests/` Hierarchy**: All scene-specific test fixtures, procedural benchmarks, and unit/integration tests MUST reside under `tests/` in packages mirroring `src/` (`tests/ingestion/`, `tests/pose_extraction/`, `tests/physics_sanitizer/`, `tests/dynamics/`, `tests/feasibility/`, `tests/exporter/`, `tests/integration/`).
* **Continuous Anatomical & Robotic Hands**: Hand models must enforce continuous kinematic connectivity (palmar web, thenar eminence, CMC-to-distal-phalanx chains with zero floating segments) and provide unified retargeting to 5-fingered anthropomorphic humanoid robot hands (`DexterousRobotHandModel`).

---

## 🔒 7. Automated Algorithmic Invariants & Solver Mandate (Zero Manual Cheating)

To guarantee scientific reproducibility and production dataset scaling, all physical twin extraction in Praxis MUST follow strict programmatic and physical invariants without manual scene scripting or ad-hoc constant tweaking:

### 1. The Automated Solver Mandate (No Manual Tweaking)
* 3D hand poses and workpiece states MUST be computed programmatically by solver algorithms from video visual observations (keypoints, bounding contours, optical flow, chromatic tracking) projected into metric 3D space.
* Hand positions and finger angles must NEVER be manually hand-tweaked or procedurally hardcoded with ad-hoc constant offsets in `src/`.
* Any discrepancy between vision observations and CAD models must be resolved through **principled, constrained optimization** (e.g. contact-constrained Inverse Kinematics and SDF projection), not manual cheating.

### 2. Anthropometric Invariants & Anatomical Bounds
* **Metric Scale Boundaries**: Total human hand length ($L_{\text{hand}}$, from carpal wrist crease to the distal tip of the middle finger) is an invariant physiological quantity strictly bounded between:
  $$150.0\text{ mm} \le L_{\text{hand}} \le 250.0\text{ mm} \quad (\text{Adult 50th percentile } \approx 184\text{ mm})$$
  Palm breadth across MCP knuckles must be bounded between $65.0\text{ mm}$ and $95.0\text{ mm}$.
  Any extracted hand model below $15\text{ cm}$ or above $25\text{ cm}$ is physically unfeasible and MUST be rejected automatically by `AnthropometricHandBounds`.
* **Rigid Bone Chain Kinematics & Explicit Metacarpal Architecture**: A hand is composed of nested rigid bone cylinders articulated by anatomical joints with physiological Degrees of Freedom (DoFs).
  - Single-point wrist fan models (where 5 fingers radiate as straight lines from one central origin) are STRICTLY FORBIDDEN.
  - The skeleton must model the true carpal base and **5 distinct, independent metacarpal bones** (I for Thumb via saddle CMC joint, II for Index, III for Middle, IV for Ring, V for Pinky) running along the palmar arch to the MCP knuckles.
  - Joint angles must respect human range-of-motion limits (MCP, PIP, DIP flexion $[0, 90^\circ-105^\circ]$, spread $[-15^\circ, +15^\circ]$). Hyperextension and impossible backwards bending are strictly forbidden.
* **Dual-Layer Osteological & Soft-Tissue Architecture (Volumetric Envelope Mandate)**:
  1. *Rigid Calcium Skeleton*: 19 articulated bone segments (carpal base, 5 metacarpals, 5 proximal, 4 intermediate, 5 distal phalanges) connected by 16 physiological joint pivots with invariant rotational limits.
  2. *Continuous Compliant Dermis Envelope*: A volumetric skin manifold wrapping the bone chains with physiological pad thicknesses ($4-6\text{ mm}$ palmar pad, $3-4\text{ mm}$ digital pulps, fleshy thenar/hypothenar eminences).
  3. *Full Flesh Coverage Specification*: Every visible anatomical digit (thumb in its true saddle-rotated abduction, index, middle, ring, pinky) MUST be identified in its true anatomical position. **Zero uncovered visible flesh**: Any video frame where visible pink/skin regions of the human operator's hand remain uncovered by the projected dermis envelope is non-compliant and must be flagged for solver correction. Visualization overlays MUST render this semi-transparent dermis envelope (capsules and fleshy pads) directly over the video frames alongside the internal osteological chains.

### 3. Bimanual Chirality, Convergence & Ergonomic Resting Pose Invariants
* **Chirality Constraint (Zero Anatomical Duplication)**: In any physical demonstration, a human operator possesses at most one left hand and at most one right hand:
  $$\text{Count}(\text{LeftHand}) \le 1, \quad \text{Count}(\text{RightHand}) \le 1$$
* **Inward Affordance Convergence & Bimanual Angle Bound**:
  - In tabletop manipulation, the angle formed between the two hands is strictly bounded between parallel and perpendicular:
    $$0^\circ \le \angle(\vec{v}_{\text{LH}}, \vec{v}_{\text{RH}}) \le 90^\circ \quad (\text{strictly } < 180^\circ)$$
  - Hands originate from complementary lateral workspaces ($X_{\text{LH}} \le X_{\text{workpiece}} \le X_{\text{RH}}$) and converge inward toward the shared workpiece centroid.
* **Biomechanical Resting Pose (Posture de Repos Physiologique)**:
  - A human hand at rest or preparing to grasp is **neither flat open nor closed tight**.
  - All 4 fingers are naturally semi-flexed inward ($15^\circ-30^\circ$ MCP flexion, $20^\circ-40^\circ$ PIP flexion).
  - The thumb is naturally oriented inward into palmar opposition/adduction ($25^\circ-45^\circ$ CMC abduction/flexion), pointing toward the palm, NEVER hyperextended or flared outward unnaturally.
* **Forearm & Arm Kinematic Continuity**:
  - Manipulation movements are driven by continuous kinematic chains spanning from shoulder and elbow through radius/ulna to carpus.
  - The entering forearm cannot be treated as a detached floating stub: its longitudinal axis, orientation, and entering velocity constrain the wrist's metric position and rotational momentum across frames.

### 4. Workpiece Primacy & Metric Viewport Calibration (Step 1 Mandate)
* **Step-by-Step Staging Mandate**: Extraction MUST follow the strict sequential priority:
  1. **Stage 1 (Workpiece First)**: The manipulated object (e.g. Master Lock No. 3) must be extracted, dimensionalized from verified web manufacturer specifications, and placed in 3D space with its true 3D volume, shape (laminated steel plates, cylindrical shackle, brass keyway), and frame-by-frame 6-DoF trajectory ($x_t, y_t, z_t, R_t$) matching visual video tracking before any hand fitting is attempted.
  2. **Camera Calibration via Workpiece Metric Ruler**: The virtual camera viewport ($FOV_y$, distance $Z$) MUST be calibrated directly against the known physical dimensions of the workpiece (e.g. Master Lock width $= 40.0\text{ mm}$ occupying the observed pixel span). The viewport must never display an arbitrary wide-angle room ($50-60\text{ cm}$) when the video records a tight macro tabletop scene ($15-18\text{ cm}$).
  3. **Stage 2 (Hand Attachment & Contact Manifold)**: Only once the workpiece 3D trajectory and camera viewport are calibrated to 1:1 metric reality are the hands fitted and snapped onto the workpiece affordances.
* **Flesh Coverage Verification Metric ($\ge 90\%$)**:
  - The projected 3D dermis envelope of the hands MUST overlap at least $90\%$ of the visible operator skin pixels on screen, audited and reported per frame. Microscopic hands or floating wireframes that fail this metric are strictly non-compliant.

### 6. Strict Prohibition of 2D Heuristic Approximations & The MuJoCo Physics Mandate
* **Prohibition of 2D Polygon / Centile Hacks**: Hand pose extraction MUST NEVER rely on 2D heuristic approximations, bounding box percentiles (`pts[np.argmin(...)]`), or arbitrary 2D polygon drawings (`cv2.fillConvexPoly`). Monocular 2D heuristics invariably hallucinate distorted anatomy and leave visible pink flesh uncovered.
* **The 3D MuJoCo Physics Engine Requirement**: Hand pose tracking must be driven by an authentic 3D articulated physics engine (**MuJoCo 3.x**):
  1. *MJCF Articulated Skeleton*: 19 rigid body segments articulated by true physiological joints with rotational limits ($[0, 90^\circ]$ MCP flexion, spread $[-15^\circ, +15^\circ]$, PIP $[0, 100^\circ]$, DIP $[0, 80^\circ]$).
  2. *Volumetric 3D Geoms*: Bones wrapped with true 3D volumetric capsules and ellipsoids ($8-14\text{ mm}$ radius) matching adult fleshy hand thickness.
  3. *Analysis-by-Synthesis*: The 3D model is projected via a calibrated virtual camera and optimized to maximize the 2D silhouette intersection-over-union ($\ge 90\%$ IoU) over visible pink skin pixels while strictly obeying contact manifolds ($SDF \ge 0$).

### 7. The 5 Grounded Physical Cues Mandate
Extraction must actively harness 5 key visual and physical cues from monocular video:
1. **Fingernails (Lits Unguéaux)**: High-luminance, low-saturation keratin plates on distal phalanges act as autonomous orientation anchors, strictly defining the 3D dorsal normal vector of each fingertip.
2. **Skin Creases (Plis Cutanés de Flexion)**: Deep dark valleys of the palmar and interphalangeal creases mark the invariant physical axes of joint hinges (PIP, DIP, MCP).
3. **Contact Ambient Occlusion Shadows (Ombres de Contact)**: Fine dark gradients between hand skin and workpiece identify the exact spatial boundary and temporal instant of physical contact ($d = 0.0\text{ mm}$).
4. **Forearm Longitudinal Cylinder Axis**: Dual edge tracking of entering arm contours constrains the carpal transverse orientation ($45-50\text{ mm}$ width) and palm plane.
5. **Dorsal Tendons (Tendons Extenseurs)**: Visible extensor tension lines on the dorsum constrain metacarpal rays II through V directly to their MCP knuckles.

### 8. Multi-Frame Temporal Dynamics & Optical Flow Constraint
* **Differential Kinematic Constraint**: Rather than treating frames as disjoint static images, hand motion is constrained across consecutive frames by dense optical flow ($\vec{v}(x,y)$).
* **Segmental Rigid Velocity Fields**: Pixels belonging to a rigid phalanx or stationary workpiece must adhere to rigid-body velocity fields ($\vec{v} = \vec{v}_0 + \vec{\omega} \times \vec{r}$). Flow divergence boundaries isolate active moving fingers from holding hands.
* **Trajectory Window Optimization**: Poses are solved over a sliding temporal window ($T = 5-10$ frames) minimizing joint acceleration jerk while maintaining continuous skin coverage and zero interpenetration.
* **Graceful Degradation for Soft/Empty Hands**: If a workpiece is deformable (sponge/toy) or the hand is empty, rigid contact constraints relax automatically to kinematic dermis tracking without pipeline failure.

---

## ⚡ 8. Dynamic Limits, Temporal Continuity & Robot Foundation Models (The 3-Method Framework)

Physical demonstrations extracted by Praxis must reflect real-world tabletop manipulation dynamics without kinematic teleportation or unphysical forces.

### 1. Kinematic Velocity, Acceleration & Smoothness Bounds
Tabletop hand manipulation recorded in fixed camera views operates under strict biological motor control bounds:
* **Velocity Bound**:
  $$\max_{t} \|\vec{v}_t\| \le 2.0\text{ m/s} \quad (\approx 7.2\text{ km/h}, \text{nominal fine manipulation } \le 1.2\text{ m/s})$$
* **Acceleration Bound**:
  $$\max_{t} \|\vec{a}_t\| \le 15.0\text{ m/s}^2 \quad (\approx 1.5\,g)$$
* **Minimum-Jerk Biological Smoothness**: Hand trajectory generation follows minimal jerk ($\|\dddot{x}\| \le 100.0\text{ m/s}^3$). High-frequency jitter or discontinuous jumps are flagged and rejected by `PhysicalContinuityAuditor`.

### 2. Inter-Frame Temporal Continuity ($C^1 / C^2$ Smoothness)
* Consecutive frames $F_t$ and $F_{t+1}$ must exhibit continuous physical transitions:
  $$\|\vec{x}_{t+1} - \vec{x}_t\| \le v_{\max} \Delta t$$
* Spatial teleportation, tracking dropouts, or instantaneous scale changes between adjacent frames are strictly forbidden. Any demonstration failing inter-frame continuity is automatically rejected.

### 3. Volumetric Mass Priors & Grasp Affordance Coherence
* **Volumetric Density Range**: Handheld workpieces typically have effective bulk densities between $0.2\text{ kg/dm}^3$ (hollow/composite) and $7.9\text{ kg/dm}^3$ (solid steel). Common handheld manipulation tools weigh between $50\text{ g}$ and $800\text{ g}$.
* **Friction Cone & Grasp Compatibility**:
  - `PRECISION_PINCH` (fingertip index-thumb): Maximum squeeze force $F_N \approx 45\text{ N}$. Under Coulomb friction ($\mu \approx 0.4$), maximum lift payload without support from underneath is strictly $\le 1.5\text{ kg}$. If a heavier mass is detected without palmar support, the sequence is physically inconsistent and rejected.
  - `PALMAR_CRADLE` (palm cupping from below): Normal reaction directly opposes gravity ($R_z \ge m g$), supporting payloads up to $8.0\text{ kg}$.
  - `POWER_WRAP`: Full cylindrical grasp with $F_N \le 350\text{ N}$, payload up to $5.0\text{ kg}$.

### 4. Web Physical Grounding & Dual-Calibration Architecture
* **Web Manufacturer Ground Truth**: Handled via `WebObjectPhysicalSpecsResolver` (`src/ingestion/object_specs_resolver.py`), which resolves manufacturer model numbers, dimensions ($L \times W \times H$), volumetric mass $m$, and material density $\rho$ directly from structured video queries.
* **Dual-Calibration Principle & Metric Scale Anchoring**:
  1. Primary metric scale is calibrated via the universal biological hand ruler ($L_{\text{hand}} \approx 184\text{ mm}$, strictly $150-250\text{ mm}$, palm breadth $82\text{ mm}$).
  2. Manipulated workpiece bounding boxes and interaction gaps are cross-validated against manufacturer CAD ground truth ($|\Delta \text{dim}| \le 20\text{ mm}$, relative error $< 25\%$).
  3. **Strict Invariant Relative Scale Ratio**: The metric ratio between the workpiece CAD dimensions and the hand dimensions MUST strictly match ground-truth manufacturer/anthropometric ratios:
     $$\text{Ratio}_{\text{width}} = \frac{W_{\text{lock}}}{W_{\text{palm}}} = \frac{40.0\text{ mm}}{82.0\text{ mm}} \approx 0.488 \quad (\pm 0.05)$$
     $$\text{Ratio}_{\text{height}} = \frac{H_{\text{lock}}}{L_{\text{hand}}} = \frac{42.0\text{ mm}}{184.0\text{ mm}} \approx 0.228 \quad (\pm 0.03)$$
     Any 3D twin where the lock appears oversized relative to the hands (e.g. ratio $> 0.65$) or microscopic (ratio $< 0.35$) is mathematically uncalibrated and MUST be rejected automatically prior to physics solving.
* **1:1 2D Screen Overlay Serialization**: Trajectory frames serialize both 3D metric joints $(X_k, Y_k, Z_k)$ and normalized 2D screen projections $(u_k/W, v_k/H)$ for all 21 joints, enabling pixel-perfect overlay rendering on real video frames without perspective drift.

### 5. The 3-Method Robot Exploitation Architecture
Praxis feeds physical manipulation data into modern robot imitation learning (LeRobot, ACT, Diffusion Policy, OpenVLA) using three complementary strategies:
1. **Method 1: Automated Curation Filter Gate (Yield Filter)**:
   Discards 100% of non-physical demonstrations (speed > 2.0 m/s, penetration > 1.0 mm, unfeasible grasps), ensuring foundation models never learn from non-physical artifacts.
2. **Method 2: Hybrid Impedance & Effort Action Space**:
   Dataset action tensors serialize both kinematic targets and impedance compliance:
   $$a_t = [q_{\text{target}}, \dot{q}_{\text{target}}, F_{\text{grip}}, K_{\text{stiffness}}]$$
   allowing target robots to perform contact-rich tasks without excessive motor torques or mechanical destruction.
3. **Method 3: Physics Tokens & VLA Conditioning Embeddings**:
   Each episode exports compact physical descriptors (`mass_class`, `grasp_type`, `continuity_score`, and feature vector embeddings) into the Parquet dataset, allowing Vision-Language-Action Transformers to condition policies directly on physical dynamics.

---

## 🎬 9. Single-Shot Continuity, Hand Presence & Goal-Directed Irreversibility

### 1. The Single-Shot Continuity Invariant (Zero-Cut Mandate)
* A physical demonstration sub-video clip MUST originate from a **single, continuous, fixed camera plane**.
* Any camera cut, angle shift, framing jump, or zoom transition implies unknown elapsed time ($\Delta t > 0$, out-of-frame editing, jump cut). Splicing through a camera cut destroys temporal and physical causality and is strictly forbidden.
* The yield filter automatically audits inter-frame pixel differences across candidate clips via `ShotBoundaryDetector` and rejects any demonstration containing an abrupt shot boundary ($\text{CutDetected} = \text{True}$).

### 2. Active Hand Manipulation Intake Filter
* Raw videos are segmented into continuous fixed shots and audited for active physical manipulation.
* Clips lacking continuous human hand presence (talking heads, room pans, static tabletop views) are discarded at Tier 1 intake.
* Acceptance condition: `HandManipulationDetector` requires active hand engagement across $\ge 65\%$ of the clip duration.

### 3. Goal-Directed Teleology & State-Transition Irreversibility (The Physical Arrow of Time)
* A valid physical manipulation sequence is **goal-directed** (*teleological*) and targets a defined mechanical objective:
  $$\text{Goal Verbs} \in \{\text{open}, \text{close}, \text{turn}, \text{rotate}, \text{screw}, \text{unscrew}, \text{separate}, \text{disassemble}, \text{insert}, \text{unlatch}, \text{fasten}, \text{bypass}\}$$
* **Thermodynamic & Physical Irreversibility**: Valid demonstrations induce a directed physical state change:
  $$\text{State}_{\text{pre}} \neq \text{State}_{\text{post}}$$
  *(e.g., closed lock $\to$ open shackle, fastened screw $\to$ loose screw, joined components $\to$ separated parts)*.
* **Rejection of Symmetrical / Idle Gestures**: Reversible motions with zero net state change (hand waving, scratching, finger drumming on a table, idle fidgeting) are uninformative demonstrations and are strictly rejected by `GoalDirectedActionValidator`.

---

## 🚫 10. STRICT BAN ON PROCEDURAL DATA GENERATION & CONVEX-HULL TOPOLOGICAL DESTRUCTION

> [!CAUTION]
> **Zero Procedural Fabrication Mandate**:
> Generating synthetic procedural sine waves (`s = 0.5 * (1 - cos(...))`), ad-hoc hardcoded trajectory offsets, or fabricated heuristic poses and claiming them as "HO3D", "DexYCB", "GRAB", "OakInk", or "ARCTIC" benchmark data is **STRICTLY FORBIDDEN**.
> Praxis exists to process, calibrate, and learn from **genuine physical demonstrations**, not to fabricate cartoonish approximations that violate physics.

### 1. Strict Prohibition of Procedural Benchmark Synthesis
* All benchmark demonstrations for the 5 official HOI databases (HO3D, DexYCB, GRAB, OakInk, ARCTIC) MUST be loaded directly from authentic dataset sequence files (`.pkl`, `.npz`, `.json`) using the official raw reader connectors (`RawHO3DReader`, `RawDexYCBReader`, `RawGRABReader`, `RawOakInkReader`, `RawARCTICReader`).
* Never invent keyframe trajectories or procedural sine-wave scripts to simulate dataset sequences. If a sequence is rendered, it MUST be the 1:1 playback of genuine recorded 3D hand joints and 6-DoF workpiece poses.

### 2. Absolute Ban on Convex-Hull Mesh Simplification (`trimesh.convex.convex_hull`)
* **Topological Preservation Mandate**: Workpieces featuring functional cavities, holes, loops, handles, apertures, or concave geometry (e.g. ceramic mugs, teapots, containers, scissors, keyways, padlock bodies) MUST NEVER be passed through `trimesh.convex.convex_hull`.
* **The "Solid Potato" Defect**: Convex hulls catastrophically destroy workpiece topology:
  - They seal hollow cup cavities into solid cylinders.
  - They weld handle loops into solid impassable bulges, making functional finger threading physically impossible and turning workpieces into deformed solid blobs.
* **Preserving Topology**: Mesh optimization for real-time depth rendering MUST preserve topological genus (holes, apertures, cavities) using fast vertex clustering, voxel grid filtering with native face indexing, or quadric decimation. Convex hulls on concave objects are strictly prohibited.

### 3. Continuous Biological MANO Surface vs. Disconnected Floating Sticks
* Hand visualizations and ground-truth renderings MUST use:
  1. The continuous 778-vertex **MANO mesh** (`MANO_RIGHT.pkl` / `MANO_LEFT.pkl`) with continuous skin manifold; OR
  2. The continuous 29 CT-scan osteological chains with elastic tension dermis.
* Disjointed, floating, broken-stick cylinders or inverted coordinate frames where the wrist touches the workpiece and fingers point backward into empty space are strictly non-compliant.

### 4. Multi-Part Articulated Object Kinematics (ARCTIC Mandate)
* Articulated workpieces (laptops, boxes with hinged lids, scissors, pliers) MUST be modeled and rendered as distinct kinematic sub-meshes connected by revolute/prismatic joints:
  - Base chassis / body remains grounded or tracked.
  - Articulated lid / screen / blade rotates or translates by the recorded articulation parameter $\theta(t)$.
* Rendering an articulated workpiece as a monolithic static block while fingers plunge through it is strictly forbidden. Hands engaging articulated parts MUST track the physical motion of the moving sub-mesh with verified positive clearance ($SDF \ge 0.5\text{ mm}$).





