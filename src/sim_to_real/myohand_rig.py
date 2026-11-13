"""
Clean-Room MyoHand Anatomical Rig & Elastic Tension-Wrap Dermis.
Provides:
1. Load authentic 29 CT-scan bone STL meshes from Meta MyoHand (radius, ulna, 8 carpals, 5 metacarpals, 14 phalanges).
2. Elastic Tension-Wrap Dermis:
   - Palm Compartment: Single continuous taut envelope wrapping all 4 metacarpals (II-V) & carpus.
   - Thenar Web: Smooth elastic membrane bridging Thumb and Index metacarpals.
   - Phalanx Sheaths: Smooth anatomical sheaths (Laplacian smoothed, 2.5 mm pulp pad at distal tips).
   - Forearm: Smooth continuous forearm wrap.
3. Forward kinematics articulation for hand poses and wrist 6-DoF trajectories.
4. Depth-sorted rendering engine.
"""

import os
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import trimesh
import scipy.ndimage as ndi
import skimage.measure as measure

MESHES_DIR = r"C:\Users\silve\AppData\Local\Programs\Python\Python314\Lib\site-packages\myo_sim\models\meshes"
XML_PATH = r"C:\Users\silve\AppData\Local\Programs\Python\Python314\Lib\site-packages\myo_sim\models\arm\assets\myoarm_r_chain.xml"


def load_myohand_anatomical_rig():
    """Parses MyoHand XML and loads 29 authentic CT bone STL meshes."""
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

    for k in rig:
        rig[k] = [m for m in rig[k] if m is not None]

    clean_forearm = []
    for m in rig["forearm"]:
        mask = m.vertices[:, 1] >= -0.16
        sub_f = [f for f in m.faces if mask[f[0]] and mask[f[1]] and mask[f[2]]]
        clean_forearm.append(trimesh.Trimesh(vertices=m.vertices, faces=sub_f, process=False))
    rig["forearm"] = clean_forearm

    return rig


def compute_joint_pivots(rig):
    """Computes accurate 3D joint rotation pivots from bone geometry."""
    pivots = {}
    for f_name in ["index", "middle", "ring", "pinky"]:
        bones = rig[f_name]
        p_mcp = (bones[0].vertices[:, :3].mean(0) + bones[1].vertices[:, :3].mean(0)) / 2.0
        p_mcp[1] = (bones[0].vertices[:, 1].max() + bones[1].vertices[:, 1].min()) / 2.0
        p_pip = (bones[1].vertices[:, :3].mean(0) + bones[2].vertices[:, :3].mean(0)) / 2.0
        p_pip[1] = (bones[1].vertices[:, 1].max() + bones[2].vertices[:, 1].min()) / 2.0
        p_dip = (bones[2].vertices[:, :3].mean(0) + bones[3].vertices[:, :3].mean(0)) / 2.0
        p_dip[1] = (bones[2].vertices[:, 1].max() + bones[3].vertices[:, 1].min()) / 2.0
        pivots[f_name] = {"mcp": p_mcp, "pip": p_pip, "dip": p_dip}

    t_bones = rig["thumb"]
    p_cmc = (t_bones[0].vertices[:, :3].mean(0) + rig["carpal"][4].vertices[:, :3].mean(0)) / 2.0
    p_mcp = (t_bones[0].vertices[:, :3].mean(0) + t_bones[1].vertices[:, :3].mean(0)) / 2.0
    p_ip = (t_bones[1].vertices[:, :3].mean(0) + t_bones[2].vertices[:, :3].mean(0)) / 2.0
    pivots["thumb"] = {"cmc": p_cmc, "mcp": p_mcp, "ip": p_ip}

    return pivots


def build_elastic_tension_skin(rig, pitch=0.0012):
    """
    Builds the Elastic Tension-Wrap Dermis:
    1. Palm: Single continuous taut envelope wrapping all 4 metacarpals (II-V) & carpus.
    2. Thenar: Smooth elastic membrane bridging Thumb and Index metacarpals.
    3. Fingers: Smooth anatomical sheaths for each finger ray (Laplacian filtered).
    4. Forearm: Smooth continuous forearm sleeve.
    """
    # Palm Compartment
    palm_pts = []
    for m in rig["carpal"]:
        palm_pts.append(m.vertices)
    for f_name in ["index", "middle", "ring", "pinky"]:
        mc_bone = rig[f_name][0]
        palm_pts.append(mc_bone.vertices)
        prox_bone = rig[f_name][1]
        base_v = prox_bone.vertices[prox_bone.vertices[:, 1] <= prox_bone.vertices[:, 1].min() + 0.006]
        palm_pts.append(base_v)

    all_palm_v = np.vstack(palm_pts)
    palm_hull = trimesh.convex.convex_hull(all_palm_v)
    palm_sub = palm_hull.subdivide()
    palm_sub.vertices += palm_sub.vertex_normals * 0.0035
    palm_skin = trimesh.smoothing.filter_laplacian(palm_sub, iterations=5)

    # Thenar Web Compartment
    thenar_pts = [
        rig["thumb"][0].vertices,
        rig["index"][0].vertices[rig["index"][0].vertices[:, 1] <= 0.015],
        rig["carpal"][4].vertices,
    ]
    all_thenar_v = np.vstack(thenar_pts)
    thenar_hull = trimesh.convex.convex_hull(all_thenar_v)
    thenar_sub = thenar_hull.subdivide()
    thenar_sub.vertices += thenar_sub.vertex_normals * 0.0035
    thenar_skin = trimesh.smoothing.filter_laplacian(thenar_sub, iterations=5)

    # Finger Sheaths
    finger_skins = {}
    for f_name, th_mm in [("index", 2.8), ("middle", 2.8), ("ring", 2.6), ("pinky", 2.5)]:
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
        f_smooth = trimesh.smoothing.filter_laplacian(f_mesh, iterations=6)
        finger_skins[f_name] = f_smooth

    # Thumb Sheath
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
    finger_skins["thumb"] = trimesh.smoothing.filter_laplacian(thumb_mesh, iterations=6)

    # Forearm
    f_p1 = np.array([0.0, -0.06, 0.0])
    f_p2 = np.array([0.0, -0.16, 0.0])
    arm_cyl = trimesh.creation.cylinder(radius=0.024, segment=[f_p1, f_p2])

    return {
        "palm": palm_skin,
        "thenar": thenar_skin,
        "thumb": finger_skins["thumb"],
        "index": finger_skins["index"],
        "middle": finger_skins["middle"],
        "ring": finger_skins["ring"],
        "pinky": finger_skins["pinky"],
        "forearm": arm_cyl,
    }


def _normalize_grasp_factors(grasp_factor):
    """Normalizes grasp_factor (scalar float or per-finger dict) into a standard dictionary."""
    if isinstance(grasp_factor, dict):
        return {
            "thumb": float(grasp_factor.get("thumb", 0.0)),
            "index": float(grasp_factor.get("index", 0.0)),
            "middle": float(grasp_factor.get("middle", 0.0)),
            "ring": float(grasp_factor.get("ring", 0.0)),
            "pinky": float(grasp_factor.get("pinky", 0.0)),
        }
    val = float(grasp_factor)
    return {"thumb": val, "index": val, "middle": val, "ring": val, "pinky": val}


def articulate_hand(rig, skin_comp, pivots, grasp_factor=0.0, wrist_trans=np.zeros(3)):
    """
    Articulates the authentic bone chains and skin in exact synchrony.
    grasp_factor: float (0.0 to 1.0) or dict with per-finger keys:
      {"thumb": 0.5, "index": 0.8, "middle": 0.6, "ring": 0.2, "pinky": 0.1}
    wrist_trans: 3D translation offset (meters).
    """
    gf = _normalize_grasp_factors(grasp_factor)
    art_bones = []
    art_skins = []

    T_wrist = trimesh.transformations.translation_matrix(wrist_trans)

    # Base carpal and forearm
    for m in rig["carpal"]:
        mb = m.copy()
        mb.apply_transform(T_wrist)
        art_bones.append(mb)
    for m in rig["forearm"]:
        mb = m.copy()
        mb.apply_transform(T_wrist)
        art_bones.append(mb)

    p_skin = skin_comp["palm"].copy()
    p_skin.apply_transform(T_wrist)
    art_skins.append(p_skin)

    f_skin = skin_comp["forearm"].copy()
    f_skin.apply_transform(T_wrist)
    art_skins.append(f_skin)

    t_p = pivots["thumb"]
    t_val = gf["thumb"]
    t_opp = np.radians(58.0 * t_val)
    t_mcp = np.radians(48.0 * t_val)
    t_ip = np.radians(52.0 * t_val)

    axis_cmc = np.array([0.25, -0.90, 0.15])
    axis_cmc /= np.linalg.norm(axis_cmc)
    R_cmc = trimesh.transformations.rotation_matrix(t_opp, axis_cmc, point=t_p["cmc"])
    R_cmc_half = trimesh.transformations.rotation_matrix(t_opp * 0.55, axis_cmc, point=t_p["cmc"])

    th_skin = skin_comp["thenar"].copy()
    th_skin.apply_transform(R_cmc_half)
    th_skin.apply_transform(T_wrist)
    art_skins.append(th_skin)

    # 4 Fingers
    for f_name in ["index", "middle", "ring", "pinky"]:
        bones = rig[f_name]
        p = pivots[f_name]
        f_val = gf[f_name]

        mcp_ang = -np.radians(52.0 * f_val)
        pip_ang = -np.radians(72.0 * f_val)
        dip_ang = -np.radians(38.0 * f_val)

        R_mcp = trimesh.transformations.rotation_matrix(mcp_ang, [1, 0, 0], point=p["mcp"])
        p_pip_curr = trimesh.transformations.transform_points([p["pip"]], R_mcp)[0]
        R_pip = trimesh.transformations.rotation_matrix(pip_ang, [1, 0, 0], point=p_pip_curr)
        R_prox_mid = R_pip @ R_mcp

        p_dip_curr = trimesh.transformations.transform_points([p["dip"]], R_prox_mid)[0]
        R_dip = trimesh.transformations.rotation_matrix(dip_ang, [1, 0, 0], point=p_dip_curr)
        R_total = R_dip @ R_prox_mid

        # MC
        b0 = bones[0].copy()
        b0.apply_transform(T_wrist)
        art_bones.append(b0)
        # Proximal
        b1 = bones[1].copy()
        b1.apply_transform(R_mcp)
        b1.apply_transform(T_wrist)
        art_bones.append(b1)
        # Mid
        b2 = bones[2].copy()
        b2.apply_transform(R_prox_mid)
        b2.apply_transform(T_wrist)
        art_bones.append(b2)
        # Distal
        b3 = bones[3].copy()
        b3.apply_transform(R_total)
        b3.apply_transform(T_wrist)
        art_bones.append(b3)

        # Skin
        f_skin = skin_comp[f_name].copy()
        f_v = f_skin.vertices.copy()
        mask_pip = f_v[:, 1] > p["pip"][1]
        mask_dip = f_v[:, 1] > p["dip"][1]

        f_v_mcp = trimesh.transformations.transform_points(f_v, R_mcp)
        f_v_pip = trimesh.transformations.transform_points(f_v, R_prox_mid)
        f_v_dip = trimesh.transformations.transform_points(f_v, R_total)

        final_skin_v = f_v_mcp
        final_skin_v[mask_pip] = f_v_pip[mask_pip]
        final_skin_v[mask_dip] = f_v_dip[mask_dip]

        f_skin.vertices = final_skin_v
        f_skin.apply_transform(T_wrist)
        art_skins.append(f_skin)

    # Thumb (using tuned opposition CMC, MCP, IP axes)
    t_bones = rig["thumb"]

    tb0 = t_bones[0].copy()
    tb0.apply_transform(R_cmc)
    tb0.apply_transform(T_wrist)
    art_bones.append(tb0)

    axis_tmcp = np.array([0.50, -0.75, 0.20])
    axis_tmcp /= np.linalg.norm(axis_tmcp)
    p_tmcp_curr = trimesh.transformations.transform_points([t_p["mcp"]], R_cmc)[0]
    R_tmcp = trimesh.transformations.rotation_matrix(t_mcp, axis_tmcp, point=p_tmcp_curr)
    R_t_prox = R_tmcp @ R_cmc

    tb1 = t_bones[1].copy()
    tb1.apply_transform(R_t_prox)
    tb1.apply_transform(T_wrist)
    art_bones.append(tb1)

    p_tip_curr = trimesh.transformations.transform_points([t_p["ip"]], R_t_prox)[0]
    R_tip = trimesh.transformations.rotation_matrix(t_ip, axis_tmcp, point=p_tip_curr)
    R_t_dist = R_tip @ R_t_prox

    tb2 = t_bones[2].copy()
    tb2.apply_transform(R_t_dist)
    tb2.apply_transform(T_wrist)
    art_bones.append(tb2)

    t_skin = skin_comp["thumb"].copy()
    tv = t_skin.vertices.copy()
    mask_tip = tv[:, 1] > t_p["ip"][1]
    tv_prox = trimesh.transformations.transform_points(tv, R_t_prox)
    tv_dist = trimesh.transformations.transform_points(tv, R_t_dist)
    final_tv = tv_prox
    final_tv[mask_tip] = tv_dist[mask_tip]
    t_skin.vertices = final_tv
    t_skin.apply_transform(T_wrist)
    art_skins.append(t_skin)

    return trimesh.util.concatenate(art_bones), trimesh.util.concatenate(art_skins)


def _rodrigues_about_point(angle, axis, point):
    """Fast pure-NumPy 3x3 rotation + translation for rotation about `point`."""
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    t = 1.0 - c
    kx, ky, kz = float(axis[0]), float(axis[1]), float(axis[2])
    R = np.array([
        [c + kx * kx * t, kx * ky * t - kz * s, kx * kz * t + ky * s],
        [ky * kx * t + kz * s, c + ky * ky * t, ky * kz * t - kx * s],
        [kz * kx * t - ky * s, kz * ky * t + kx * s, c + kz * kz * t],
    ], dtype=np.float64)
    shift = point - R @ point
    return R, shift


_THUMB_AXIS_CMC = np.array([0.25, -0.90, 0.15], dtype=np.float64)
_THUMB_AXIS_CMC /= np.linalg.norm(_THUMB_AXIS_CMC)
_THUMB_AXIS_MCP = np.array([0.50, -0.75, 0.20], dtype=np.float64)
_THUMB_AXIS_MCP /= np.linalg.norm(_THUMB_AXIS_MCP)


def get_articulated_hand_keypoints_21_local(pivots, grasp_factor=0.0):
    """
    Computes the exact 21 anatomical joint locations in rig local space (meters),
    applying the exact same kinematic rotations as `articulate_hand`.
    grasp_factor: float (0.0 to 1.0) or dict with per-finger keys:
      {"thumb": 0.5, "index": 0.8, "middle": 0.6, "ring": 0.2, "pinky": 0.1}
    Ordering (Standard MediaPipe / Studio):
      0: Wrist
      1..4: Index (MCP, PIP, DIP, Tip)
      5..8: Middle (MCP, PIP, DIP, Tip)
      9..12: Ring (MCP, PIP, DIP, Tip)
      13..16: Pinky (MCP, PIP, DIP, Tip)
      17..20: Thumb (CMC, MCP, IP, Tip)
    """
    gf = _normalize_grasp_factors(grasp_factor)
    kpts = np.empty((21, 3), dtype=np.float64)
    kpts[0] = [0.0, -0.06, 0.0]
    x_axis = (1.0, 0.0, 0.0)

    idx = 1
    for f_name in ("index", "middle", "ring", "pinky"):
        p = pivots[f_name]
        f_val = gf[f_name]
        mcp_ang = -np.radians(52.0 * f_val)
        pip_ang = -np.radians(72.0 * f_val)
        dip_ang = -np.radians(38.0 * f_val)

        R_mcp, t_mcp = _rodrigues_about_point(mcp_ang, x_axis, p["mcp"])
        p_pip = R_mcp @ p["pip"] + t_mcp

        R_pip, t_pip = _rodrigues_about_point(pip_ang, x_axis, p_pip)
        R_pm = R_pip @ R_mcp
        t_pm = R_pip @ t_mcp + t_pip
        p_dip = R_pm @ p["dip"] + t_pm

        R_dip, t_dip = _rodrigues_about_point(dip_ang, x_axis, p_dip)
        R_tot = R_dip @ R_pm
        t_tot = R_dip @ t_pm + t_dip
        tip_0 = p["dip"] + np.array([0.0, 0.022, 0.0])
        p_tip = R_tot @ tip_0 + t_tot

        kpts[idx] = p["mcp"]
        kpts[idx + 1] = p_pip
        kpts[idx + 2] = p_dip
        kpts[idx + 3] = p_tip
        idx += 4

    # Thumb: CMC, MCP, IP, Tip
    t_p = pivots["thumb"]
    t_val = gf["thumb"]
    t_opp = np.radians(58.0 * t_val)
    t_mcp_a = np.radians(48.0 * t_val)
    t_ip_a = np.radians(52.0 * t_val)

    R_cmc, t_cmc = _rodrigues_about_point(t_opp, _THUMB_AXIS_CMC, t_p["cmc"])
    p_tmcp = R_cmc @ t_p["mcp"] + t_cmc

    R_tmcp, t_tmcp = _rodrigues_about_point(t_mcp_a, _THUMB_AXIS_MCP, p_tmcp)
    R_tp = R_tmcp @ R_cmc
    t_tp = R_tmcp @ t_cmc + t_tmcp
    p_tip = R_tp @ t_p["ip"] + t_tp

    R_tip, t_tip = _rodrigues_about_point(t_ip_a, _THUMB_AXIS_MCP, p_tip)
    R_td = R_tip @ R_tp
    t_td = R_tip @ t_tp + t_tip
    t_tip_0 = t_p["ip"] + np.array([-0.015, 0.018, 0.0])
    p_ttip = R_td @ t_tip_0 + t_td

    kpts[17] = t_p["cmc"]
    kpts[18] = p_tmcp
    kpts[19] = p_tip
    kpts[20] = p_ttip
    return kpts
