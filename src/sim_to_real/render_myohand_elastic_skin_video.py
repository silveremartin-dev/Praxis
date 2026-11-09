"""
MyoHand Elastic Tension-Wrap Skin & Dynamic Motion Video Generator.

Implements the user's explicit design:
1. Focuses 100% on MyoHand CT-scan osteology (MANO completely set aside).
2. Elastic Tension-Wrap / Shrink-Wrap Dermis:
   - Palm Compartment: Encloses all 4 metacarpals (II, III, IV, V) and 8 carpals
     into a single continuous taut elastic block (no hollow crevices between metacarpals).
   - Thenar Web: Smooth elastic web spanning between Thumb and Index metacarpals.
   - Fingers: Smooth anatomical sheaths (Laplacian smoothed, 2.5 mm pulp pad at distal tips).
   - Forearm: Smooth continuous forearm sleeve (zero floating spherical droplets).
3. Motion Video:
   - 60 frames (2.0s @ 30 FPS) smooth biological flexion cycle (open -> grasp -> open).
   - 3 synchronized panels:
     Panel 1: Squelette seul (29 authentic CT-scan STL bones articulating).
     Panel 2: Peau élastique seule (Taut skin moving in 1:1 synchrony).
     Panel 3: Surimpression 1:1 (Translucent dermis + cyan outline showing bones moving inside).
   - Emits MP4 video & GIF animation.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import trimesh
import scipy.ndimage as ndi
import skimage.measure as measure
import imageio

OUT_DIR = r"C:\Users\silve\.gemini\antigravity\brain\5eb7cf8d-a6d8-47a0-ad1d-925676cd6bf3"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs("data/clips", exist_ok=True)

MESHES_DIR = r"C:\Users\silve\AppData\Local\Programs\Python\Python314\Lib\site-packages\myo_sim\models\meshes"
XML_PATH = r"C:\Users\silve\AppData\Local\Programs\Python\Python314\Lib\site-packages\myo_sim\models\arm\assets\myoarm_r_chain.xml"

IMG_H, IMG_W = 800, 600
SCALE_PX = 3200.0

LIGHT_DIR = np.array([0.25, 0.35, 0.9])
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)


def project(pts):
    u = IMG_W / 2.0 + pts[:, 0] * SCALE_PX
    v = (IMG_H / 2.0 + 35) - pts[:, 1] * SCALE_PX
    return np.stack([u, v], axis=-1).astype(np.int32)


def render_mesh_depth_sorted(mesh, color_mode="bone", base_img=None):
    """
    Renders a 3D mesh with true back-to-front depth sorting and two-sided directional shading.
    """
    if base_img is None:
        img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    else:
        img = base_img.copy()

    v = mesh.vertices
    f = mesh.faces
    if len(f) == 0:
        return img

    pts_2d = project(v)
    z_centers = v[f, 2].mean(axis=1)
    order = np.argsort(z_centers)

    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    norm_len = np.linalg.norm(normals, axis=1, keepdims=True)
    norm_len[norm_len < 1e-8] = 1.0
    normals = normals / norm_len

    diffuse = np.abs(np.dot(normals, LIGHT_DIR))

    if color_mode == "bone":
        vals = np.clip(215 * diffuse + 40, 40, 255).astype(np.uint8)
        for idx in order:
            val = int(vals[idx])
            cv2.fillConvexPoly(img, pts_2d[f[idx]], (val, val, int(val * 0.94)), cv2.LINE_AA)
    elif color_mode == "skin":
        b_vals = np.clip(160 * diffuse + 45, 30, 255).astype(np.uint8)
        g_vals = np.clip(185 * diffuse + 45, 30, 255).astype(np.uint8)
        r_vals = np.clip(225 * diffuse + 30, 30, 255).astype(np.uint8)
        for idx in order:
            b = int(b_vals[idx])
            g = int(g_vals[idx])
            r = int(r_vals[idx])
            cv2.fillConvexPoly(img, pts_2d[f[idx]], (b, g, r), cv2.LINE_AA)
    elif color_mode == "superposition_skin":
        for idx in order:
            d = diffuse[idx]
            b = int(60 * d + 20)
            g = int(70 * d + 20)
            r = int(80 * d + 20)
            cv2.fillConvexPoly(img, pts_2d[f[idx]], (b, g, r), cv2.LINE_AA)

    return img


# =============================================================================
# 1. LOAD AUTHENTIC MYOHAND BONES & HIERARCHY
# =============================================================================
def load_myohand_anatomical_rig():
    print("[OSTEOLOGY] Parsing MyoHand XML and loading 29 authentic CT bone meshes...")
    tree = ET.parse(XML_PATH)
    root = tree.getroot()

    def parse_bodies(element, parent_T=np.eye(4)):
        bones_list = []
        pos_str = element.attrib.get("pos", "0 0 0")
        pos = np.array([float(x) for x in pos_str.split()])
        T = np.eye(4)
        T[:3, 3] = pos
        if "quat" in element.attrib:
            q = [float(x) for x in element.attrib["quat"].split()]
            R = trimesh.transformations.quaternion_matrix(q)
            T[:3, :3] = R[:3, :3]
        elif "euler" in element.attrib:
            e = [float(x) for x in element.attrib["euler"].split()]
            R = trimesh.transformations.euler_matrix(e[0], e[1], e[2])
            T[:3, :3] = R[:3, :3]
        world_T = parent_T @ T
        for geom in element.findall("geom"):
            mesh_attr = geom.attrib.get("mesh")
            if mesh_attr:
                bones_list.append((mesh_attr, world_T))
        for child in element.findall("body"):
            bones_list.extend(parse_bodies(child, world_T))
        return bones_list

    bones_parsed = parse_bodies(root)

    w_pt = np.array([0.005, -0.560, 0.175])
    m_pt = np.array([0.008, -0.711, 0.196])
    t_pt = np.array([0.057, -0.638, 0.144])
    p_pt = np.array([-0.027, -0.685, 0.168])

    long_v = m_pt - w_pt
    long_v /= np.linalg.norm(long_v)

    lat_v = t_pt - p_pt
    lat_v = lat_v - np.dot(lat_v, long_v) * long_v
    lat_v /= np.linalg.norm(lat_v)

    norm_v = np.cross(lat_v, long_v)
    norm_v /= np.linalg.norm(norm_v)

    R_align = np.vstack([-lat_v, long_v, -norm_v])
    scale_myo = 0.184 / max(np.linalg.norm(m_pt - w_pt), 0.05)

    def load_transformed_mesh(mesh_prefix):
        for mesh_name, T in bones_parsed:
            base_name = mesh_name.replace("_r", "") + ".stl"
            file_path = os.path.join(MESHES_DIR, base_name)
            if not os.path.exists(file_path):
                file_path = os.path.join(MESHES_DIR, mesh_name + ".stl")
            if os.path.exists(file_path) and mesh_name.startswith(mesh_prefix):
                m = trimesh.load(file_path)
                m.apply_transform(T)
                v_al = (m.vertices - w_pt) @ R_align.T + np.array([0.0, -0.06, 0.0])
                v_al *= scale_myo
                return trimesh.Trimesh(vertices=v_al, faces=m.faces, process=False)
        return None

    rig = {
        "forearm": [load_transformed_mesh("radius"), load_transformed_mesh("ulna")],
        "carpal": [
            load_transformed_mesh(n)
            for n in ["scaphoid", "lunate", "triquetrum", "pisiform", "trapezium", "trapezoid", "capitate", "hamate"]
        ],
        "thumb": [load_transformed_mesh("1mc"), load_transformed_mesh("thumbprox"), load_transformed_mesh("thumbdist")],
        "index": [load_transformed_mesh(n) for n in ["2mc", "2proxph", "2midph", "2distph"]],
        "middle": [load_transformed_mesh(n) for n in ["3mc", "3proxph", "3midph", "3distph"]],
        "ring": [load_transformed_mesh(n) for n in ["4mc", "4proxph", "4midph", "4distph"]],
        "pinky": [load_transformed_mesh(n) for n in ["5mc", "5proxph", "5midph", "5distph"]],
    }

    # Clean None meshes
    for k in rig:
        rig[k] = [m for m in rig[k] if m is not None]

    # Forearm: crop Y >= -0.16
    clean_forearm = []
    for m in rig["forearm"]:
        mask = m.vertices[:, 1] >= -0.16
        sub_f = [f for f in m.faces if mask[f[0]] and mask[f[1]] and mask[f[2]]]
        clean_forearm.append(trimesh.Trimesh(vertices=m.vertices, faces=sub_f, process=False))
    rig["forearm"] = clean_forearm

    return rig


# =============================================================================
# 2. COMPUTE JOINT PIVOTS AUTOMATICALLY FROM BONE MESHES
# =============================================================================
def compute_joint_pivots(rig):
    pivots = {}
    for f_name in ["index", "middle", "ring", "pinky"]:
        bones = rig[f_name]
        # MCP pivot: between MC head and Proximal base
        p_mcp = (bones[0].vertices[:, :3].mean(0) + bones[1].vertices[:, :3].mean(0)) / 2.0
        p_mcp[1] = (bones[0].vertices[:, 1].max() + bones[1].vertices[:, 1].min()) / 2.0
        # PIP pivot
        p_pip = (bones[1].vertices[:, :3].mean(0) + bones[2].vertices[:, :3].mean(0)) / 2.0
        p_pip[1] = (bones[1].vertices[:, 1].max() + bones[2].vertices[:, 1].min()) / 2.0
        # DIP pivot
        p_dip = (bones[2].vertices[:, :3].mean(0) + bones[3].vertices[:, :3].mean(0)) / 2.0
        p_dip[1] = (bones[2].vertices[:, 1].max() + bones[3].vertices[:, 1].min()) / 2.0
        pivots[f_name] = {"mcp": p_mcp, "pip": p_pip, "dip": p_dip}

    # Thumb: CMC, MCP, IP
    t_bones = rig["thumb"]
    p_cmc = (t_bones[0].vertices[:, :3].mean(0) + rig["carpal"][4].vertices[:, :3].mean(0)) / 2.0
    p_mcp = (t_bones[0].vertices[:, :3].mean(0) + t_bones[1].vertices[:, :3].mean(0)) / 2.0
    p_ip = (t_bones[1].vertices[:, :3].mean(0) + t_bones[2].vertices[:, :3].mean(0)) / 2.0
    pivots["thumb"] = {"cmc": p_cmc, "mcp": p_mcp, "ip": p_ip}

    return pivots


# =============================================================================
# 3. BUILD ELASTIC TENSION-WRAP DERMIS (THE USER'S MORPHOLOGY MODEL)
# =============================================================================
def build_elastic_tension_skin(rig):
    """
    Builds the Elastic Tension-Wrap Dermis:
    1. Palm Compartment: Single continuous taut envelope wrapping all 4 metacarpals (II-V) & carpus.
    2. Thenar Web: Smooth elastic membrane bridging Thumb Metacarpal I and Index Metacarpal II.
    3. Phalanx Sheaths: Smooth anatomical dermis sheaths for each finger phalanx chain (no bumpy cellulite).
    4. Forearm: Smooth continuous forearm wrap without floating spherical droplets.
    """
    print("[ELASTIC DERMIS] Building unified palm tension block and smooth finger sheaths...")

    # A. PALM TAUT ENVELOPE (Carpus + Metacarpals II, III, IV, V)
    palm_pts = []
    for m in rig["carpal"]:
        palm_pts.append(m.vertices)
    for f_name in ["index", "middle", "ring", "pinky"]:
        mc_bone = rig[f_name][0]  # Metacarpal bone
        palm_pts.append(mc_bone.vertices)
        # Also include proximal base of proximal phalanx to seal the knuckle line
        prox_bone = rig[f_name][1]
        base_v = prox_bone.vertices[prox_bone.vertices[:, 1] <= prox_bone.vertices[:, 1].min() + 0.006]
        palm_pts.append(base_v)

    all_palm_v = np.vstack(palm_pts)
    palm_hull = trimesh.convex.convex_hull(all_palm_v)
    palm_sub = palm_hull.subdivide().subdivide()
    # Dilate by 3.5 mm for dorsal skin and palmar subcutaneous pad
    palm_sub.vertices += palm_sub.vertex_normals * 0.0035
    palm_skin = trimesh.smoothing.filter_laplacian(palm_sub, iterations=5)

    # B. THENAR WEB COMPARTMENT (Metacarpal I + Trapezoid/Capitate base)
    thenar_pts = [
        rig["thumb"][0].vertices,  # Metacarpal I
        rig["index"][0].vertices[rig["index"][0].vertices[:, 1] <= 0.015],  # Proximal half of MC II
        rig["carpal"][4].vertices,  # Trapezium
    ]
    all_thenar_v = np.vstack(thenar_pts)
    thenar_hull = trimesh.convex.convex_hull(all_thenar_v)
    thenar_sub = thenar_hull.subdivide().subdivide()
    thenar_sub.vertices += thenar_sub.vertex_normals * 0.0035
    thenar_skin = trimesh.smoothing.filter_laplacian(thenar_sub, iterations=5)

    # C. FINGER SMOOTH SHEATHS (Per finger ray, from MCP knuckles to fingertip)
    finger_skins = {}
    pitch = 0.0008  # 0.8 mm voxel grid for smooth definition

    for f_name, th_mm in [("index", 2.8), ("middle", 2.8), ("ring", 2.6), ("pinky", 2.5)]:
        # Phalanges: Proximal, Intermediate, Distal
        ph_bones = rig[f_name][1:]
        all_v = np.vstack([m.vertices for m in ph_bones])
        margin = 0.006
        min_b = all_v.min(axis=0) - margin
        max_b = all_v.max(axis=0) + margin
        shape = np.ceil((max_b - min_b) / pitch).astype(int) + 1
        grid = np.zeros(shape, dtype=bool)
        idx = np.floor((all_v - min_b) / pitch).astype(int)
        idx = np.clip(idx, 0, shape - 1)
        grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True

        edt = ndi.distance_transform_edt(~grid) * (pitch * 1000.0)
        verts_vox, faces, _, _ = measure.marching_cubes(edt, level=th_mm)
        verts = min_b + verts_vox * pitch
        f_mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        f_smooth = trimesh.smoothing.filter_laplacian(f_mesh, iterations=8)
        finger_skins[f_name] = f_smooth

    # Thumb Phalanges (Proximal + Distal)
    t_ph_bones = rig["thumb"][1:]
    all_tv = np.vstack([m.vertices for m in t_ph_bones])
    min_tb = all_tv.min(axis=0) - 0.006
    max_tb = all_tv.max(axis=0) + 0.006
    shape_t = np.ceil((max_tb - min_tb) / pitch).astype(int) + 1
    grid_t = np.zeros(shape_t, dtype=bool)
    idx_t = np.floor((all_tv - min_tb) / pitch).astype(int)
    idx_t = np.clip(idx_t, 0, shape_t - 1)
    grid_t[idx_t[:, 0], idx_t[:, 1], idx_t[:, 2]] = True
    edt_t = ndi.distance_transform_edt(~grid_t) * (pitch * 1000.0)
    verts_vox_t, faces_t, _, _ = measure.marching_cubes(edt_t, level=3.0)
    verts_t = min_tb + verts_vox_t * pitch
    thumb_mesh = trimesh.Trimesh(vertices=verts_t, faces=faces_t, process=False)
    finger_skins["thumb"] = trimesh.smoothing.filter_laplacian(thumb_mesh, iterations=8)

    # D. FOREARM SLEEVE (Radius & Ulna clean cylinder, no floating droplets)
    forearm_pts = np.vstack([m.vertices for m in rig["forearm"]])
    # Bounding cylinder around forearm points
    r_center = forearm_pts[:, :3].mean(0)
    f_p1 = np.array([0.0, -0.06, 0.0])
    f_p2 = np.array([0.0, -0.16, 0.0])
    arm_cyl = trimesh.creation.cylinder(radius=0.024, segment=[f_p1, f_p2])

    skin_components = {
        "palm": palm_skin,
        "thenar": thenar_skin,
        "thumb": finger_skins["thumb"],
        "index": finger_skins["index"],
        "middle": finger_skins["middle"],
        "ring": finger_skins["ring"],
        "pinky": finger_skins["pinky"],
        "forearm": arm_cyl,
    }
    return skin_components


# =============================================================================
# 4. KINEMATIC ARTICULATION FUNCTION (BONES + SKIN SYNCHRONY)
# =============================================================================
def articulate_hand(rig, skin_comp, pivots, theta_norm):
    """
    Applies anatomical joint rotations for flexion/grasp to bones and skin in exact synchrony.
    theta_norm: 0.0 (flat open) to 1.0 (firm grasp).
    """
    art_bones = []
    art_skins = []

    # Unmoving base: Carpus, Forearm, Palm Skin, Forearm Skin
    for m in rig["carpal"]:
        art_bones.append(m)
    for m in rig["forearm"]:
        art_bones.append(m)

    art_skins.append(skin_comp["palm"])
    art_skins.append(skin_comp["forearm"])
    art_skins.append(skin_comp["thenar"])

    # 4 Fingers: Index, Middle, Ring, Pinky
    # In each finger:
    # Metacarpal (bone 0) is stationary in palm.
    # Proximal phalanx (bone 1) rotates around MCP pivot.
    # Intermediate phalanx (bone 2) rotates around MCP + PIP pivots.
    # Distal phalanx (bone 3) rotates around MCP + PIP + DIP pivots.
    for f_name in ["index", "middle", "ring", "pinky"]:
        bones = rig[f_name]
        p = pivots[f_name]

        # Flexion angles towards palm (-Z)
        mcp_ang = -np.radians(50.0 * theta_norm)
        pip_ang = -np.radians(70.0 * theta_norm)
        dip_ang = -np.radians(35.0 * theta_norm)

        # Transforms
        R_mcp = trimesh.transformations.rotation_matrix(mcp_ang, [1, 0, 0], point=p["mcp"])
        p_pip_curr = trimesh.transformations.transform_points([p["pip"]], R_mcp)[0]
        R_pip = trimesh.transformations.rotation_matrix(pip_ang, [1, 0, 0], point=p_pip_curr)
        R_prox_mid = R_pip @ R_mcp

        p_dip_curr = trimesh.transformations.transform_points([p["dip"]], R_prox_mid)[0]
        R_dip = trimesh.transformations.rotation_matrix(dip_ang, [1, 0, 0], point=p_dip_curr)
        R_total = R_dip @ R_prox_mid

        # Bone 0 (Metacarpal)
        art_bones.append(bones[0])
        # Bone 1 (Proximal Phalanx)
        b1 = bones[1].copy()
        b1.apply_transform(R_mcp)
        art_bones.append(b1)
        # Bone 2 (Intermediate Phalanx)
        b2 = bones[2].copy()
        b2.apply_transform(R_prox_mid)
        art_bones.append(b2)
        # Bone 3 (Distal Phalanx)
        b3 = bones[3].copy()
        b3.apply_transform(R_total)
        art_bones.append(b3)

        # Finger Skin: follows the articulated phalanx chain!
        f_skin = skin_comp[f_name].copy()
        # Skin points flex smoothly according to their Y position along the finger
        f_v = f_skin.vertices.copy()
        mask_pip = f_v[:, 1] > p["pip"][1]
        mask_dip = f_v[:, 1] > p["dip"][1]

        # Apply MCP rotation to all finger skin
        f_v_mcp = trimesh.transformations.transform_points(f_v, R_mcp)
        # Apply PIP rotation to mid + distal skin
        f_v_pip = trimesh.transformations.transform_points(f_v, R_prox_mid)
        # Apply DIP rotation to distal tip skin
        f_v_dip = trimesh.transformations.transform_points(f_v, R_total)

        final_skin_v = f_v_mcp
        final_skin_v[mask_pip] = f_v_pip[mask_pip]
        final_skin_v[mask_dip] = f_v_dip[mask_dip]

        f_skin.vertices = final_skin_v
        art_skins.append(f_skin)

    # Thumb: CMC opposition + MCP + IP
    t_bones = rig["thumb"]
    t_p = pivots["thumb"]
    t_opp = np.radians(30.0 * theta_norm)
    t_mcp = -np.radians(35.0 * theta_norm)
    t_ip = -np.radians(40.0 * theta_norm)

    # CMC rotation (opposition inward around diagonal axis)
    axis_cmc = np.array([0.4, 0.7, 0.5])
    axis_cmc /= np.linalg.norm(axis_cmc)
    R_cmc = trimesh.transformations.rotation_matrix(t_opp, axis_cmc, point=t_p["cmc"])

    # Bone 0 (Thumb MC)
    tb0 = t_bones[0].copy()
    tb0.apply_transform(R_cmc)
    art_bones.append(tb0)

    # MCP rotation
    p_tmcp_curr = trimesh.transformations.transform_points([t_p["mcp"]], R_cmc)[0]
    R_tmcp = trimesh.transformations.rotation_matrix(t_mcp, [1, 0, 0], point=p_tmcp_curr)
    R_t_prox = R_tmcp @ R_cmc

    tb1 = t_bones[1].copy()
    tb1.apply_transform(R_t_prox)
    art_bones.append(tb1)

    # IP rotation
    p_tip_curr = trimesh.transformations.transform_points([t_p["ip"]], R_t_prox)[0]
    R_tip = trimesh.transformations.rotation_matrix(t_ip, [1, 0, 0], point=p_tip_curr)
    R_t_dist = R_tip @ R_t_prox

    tb2 = t_bones[2].copy()
    tb2.apply_transform(R_t_dist)
    art_bones.append(tb2)

    # Thumb Skin
    t_skin = skin_comp["thumb"].copy()
    tv = t_skin.vertices.copy()
    mask_tip = tv[:, 1] > t_p["ip"][1]
    tv_prox = trimesh.transformations.transform_points(tv, R_t_prox)
    tv_dist = trimesh.transformations.transform_points(tv, R_t_dist)
    final_tv = tv_prox
    final_tv[mask_tip] = tv_dist[mask_tip]
    t_skin.vertices = final_tv
    art_skins.append(t_skin)

    full_skel = trimesh.util.concatenate(art_bones)
    full_skin = trimesh.util.concatenate(art_skins)
    return full_skel, full_skin


# =============================================================================
# 5. GENERATE MULTI-PANEL VIDEO (WITH AND WITHOUT SKIN)
# =============================================================================
def generate_motion_video():
    rig = load_myohand_anatomical_rig()
    pivots = compute_joint_pivots(rig)
    skin_comp = build_elastic_tension_skin(rig)

    num_frames = 60
    fps = 30
    video_path_clips = "data/clips/myohand_motion_elastic_skin.mp4"
    video_path_brain = os.path.join(OUT_DIR, "myohand_motion_elastic_skin.mp4")
    gif_path = os.path.join(OUT_DIR, "myohand_motion_elastic_skin.gif")

    print(f"[VIDEO] Rendering {num_frames} frames of natural grasp articulation (3 panels: Squelette | Peau | Surimpression)...")

    writer_clips = imageio.get_writer(video_path_clips, fps=fps, codec="libx264", quality=8)
    writer_brain = imageio.get_writer(video_path_brain, fps=fps, codec="libx264", quality=8)
    gif_frames = []

    def banner(img, t, s):
        out = img.copy()
        cv2.rectangle(out, (0, 0), (IMG_W, 55), (18, 22, 28), -1)
        cv2.putText(out, t, (12, 24), cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(out, s, (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 220, 255), 1, cv2.LINE_AA)
        return out

    for i in range(num_frames):
        # Minimum-jerk sinusoidal grasp cycle (0 -> 1 -> 0)
        s = 0.5 * (1.0 - np.cos(2.0 * np.pi * i / float(num_frames)))

        # Articulate bones and skin
        skel_m, skin_m = articulate_hand(rig, skin_comp, pivots, theta_norm=s)

        # 1. Panel Squelette seul
        p_skel = render_mesh_depth_sorted(skel_m, color_mode="bone")
        p_skel = banner(p_skel, "SQUELETTE MYOHAND (29 OS CT)", f"Articulation biomecanique | Flexion = {int(s*100)}%")

        # 2. Panel Peau seule (Elastic tension wrap)
        p_skin = render_mesh_depth_sorted(skin_m, color_mode="skin")
        p_skin = banner(p_skin, "PEAU ELASTIQUE (BLOC PAUME)", "Derme continu sans creux | Doigts separes")

        # 3. Panel Surimpression 1:1
        p_super = render_mesh_depth_sorted(skin_m, color_mode="superposition_skin")
        gray = cv2.cvtColor(p_super, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(p_super, contours, -1, (0, 220, 255), 2, cv2.LINE_AA)
        p_super = render_mesh_depth_sorted(skel_m, color_mode="bone", base_img=p_super)
        p_super = banner(p_super, "SURIMPRESSION SYNCHRONE 1:1", "Os reels articulant sous la peau elastique")

        # Combine into 3-panel frame (1800 x 800)
        triptych = np.hstack([p_skel, p_skin, p_super])
        rgb_frame = cv2.cvtColor(triptych, cv2.COLOR_BGR2RGB)

        writer_clips.append_data(rgb_frame)
        writer_brain.append_data(rgb_frame)

        # Sample for GIF (every 2nd frame)
        if i % 2 == 0:
            small = cv2.resize(rgb_frame, (900, 400), interpolation=cv2.INTER_AREA)
            gif_frames.append(small)

        if i == 0:
            # Save Frame 0 master still image
            frame0_path = os.path.join(OUT_DIR, "myohand_elastic_skin_still.jpg")
            cv2.imwrite(frame0_path, triptych)

            # Update master comparison with X-ray
            xray = cv2.imread(os.path.join(OUT_DIR, "xray_hand_anatomy.jpg"))
            p_xray = cv2.resize(xray, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
            cv2.rectangle(p_xray, (0, 0), (IMG_W, 55), (18, 22, 28), -1)
            cv2.putText(p_xray, "VOTRE RADIOGRAPHIE (PA)", (12, 24), cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(p_xray, "Verite terrain medicale", (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 120), 1, cv2.LINE_AA)

            quad = np.hstack([p_xray, p_skel, p_skin, p_super])
            cv2.imwrite(os.path.join(OUT_DIR, "two_pipelines_vs_xray_comparison.jpg"), quad)

            matrix = np.vstack([triptych, np.hstack([p_xray, p_skin, p_super])])
            cv2.imwrite(os.path.join(OUT_DIR, "two_pipelines_full_matrix_board.jpg"), matrix)

        if i % 15 == 0:
            print(f"  [FRAME {i:02d}/{num_frames}] Rendered and encoded...")

    writer_clips.close()
    writer_brain.close()
    imageio.mimsave(gif_path, gif_frames, fps=15, loop=0)

    print(f"[SUCCESS] Saved MP4 Video (clips): {video_path_clips}")
    print(f"[SUCCESS] Saved MP4 Video (brain): {video_path_brain}")
    print(f"[SUCCESS] Saved GIF Animation: {gif_path}")


if __name__ == "__main__":
    generate_motion_video()
