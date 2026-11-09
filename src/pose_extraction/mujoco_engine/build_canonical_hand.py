"""
Canonical Anatomical Human Hand & Forearm Model for MuJoCo 3.x
Generates physically grounded, anatomically proportioned Left & Right hands:
- Forearm: Realistic muscular taper from elbow to carpal wrist.
- Palm: Solid volumetric fleshy palm with thenar eminence, hypothenar eminence,
  palmar arch, and distinct metacarpal rays (no hollow gaps or "moignon" stubs).
- Thumb: True opposable saddle joint (CMC) oriented into palmar opposition.
- 4 Digits: Anatomical lengths, physiological joint ranges (flexion strictly palmar, spread).
- Workpiece: Master Lock No. 3 CAD with volumetric physical specifications.
"""

import os
import numpy as np
import mujoco
import cv2

def generate_canonical_mjcf(output_path: str = "src/pose_extraction/mujoco_engine/canonical_hands.xml"):
    xml_content = """<mujoco model="praxis_canonical_human_hands">
  <compiler angle="degree" coordinate="local"/>
  <option gravity="0 0 -9.81" timestep="0.002"/>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.65 0.63 0.60" diffuse="0.75 0.72 0.68" specular="0.25 0.25 0.25"/>
  </visual>
  <asset>
    <material name="skin_mat" rgba="0.93 0.73 0.62 1.0" specular="0.18" shininess="0.12"/>
    <material name="skin_palm_mat" rgba="0.96 0.78 0.68 1.0" specular="0.12" shininess="0.08"/>
    <material name="skin_knuckle_mat" rgba="0.90 0.68 0.58 1.0" specular="0.22" shininess="0.15"/>
    <material name="nail_mat" rgba="0.98 0.88 0.82 1.0" specular="0.45" shininess="0.40"/>
    <material name="steel_mat" rgba="0.80 0.78 0.75 1.0" specular="0.45" shininess="0.35"/>
    <material name="steel_dark_mat" rgba="0.60 0.58 0.55 1.0" specular="0.35" shininess="0.25"/>
    <material name="chrome_mat" rgba="0.96 0.94 0.92 1.0" specular="0.95" shininess="0.95"/>
    <material name="bumper_mat" rgba="0.92 0.14 0.12 1.0" specular="0.25" shininess="0.15"/>
    <material name="brass_mat" rgba="0.88 0.72 0.28 1.0" specular="0.55" shininess="0.55"/>
    <material name="rivet_mat" rgba="0.40 0.38 0.36 1.0"/>
    <material name="tool_mat" rgba="0.85 0.85 0.88 1.0" specular="0.80" shininess="0.70"/>
  </asset>

  <worldbody>
    <!-- Multi-perspective cameras -->
    <camera name="table_cam" pos="0 -0.06 0.315" euler="14 0 0" fovy="42"/>
    <camera name="front_cam" pos="0 -0.32 0.08" euler="72 0 0" fovy="45"/>
    <camera name="side_cam" pos="0.32 -0.02 0.10" euler="65 0 90" fovy="45"/>
    <camera name="top_cam" pos="0 0.02 0.38" euler="0 0 0" fovy="45"/>

    <!-- Reference Ground Plane (Tabletop) -->
    <geom name="table_surface" type="plane" size="0.4 0.4 0.01" pos="0 0 -0.04" rgba="0.22 0.23 0.25 1.0"/>

    <!-- ================================================================= -->
    <!-- WORKPIECE: Master Lock No. 3 & Tension Wrench                     -->
    <!-- ================================================================= -->
    <body name="workpiece_masterlock" pos="0 0 0">
      <joint name="wp_tx" type="slide" axis="1 0 0" range="-0.30 0.30"/>
      <joint name="wp_ty" type="slide" axis="0 1 0" range="-0.30 0.30"/>
      <joint name="wp_tz" type="slide" axis="0 0 1" range="-0.20 0.20"/>
      <joint name="wp_yaw" type="hinge" axis="0 0 1" range="-180 180"/>
      <joint name="wp_pitch" type="hinge" axis="1 0 0" range="-90 90"/>
      <joint name="wp_roll" type="hinge" axis="0 1 0" range="-90 90"/>

      <!-- Body laminated plates: 40mm wide (X: +/-20mm), 19mm deep (Y: +/-9.5mm), 42mm tall (Z) -->
      <geom name="wp_bumper" type="box" size="0.0205 0.010 0.005" pos="0 0 -0.016" material="bumper_mat" mass="0.015"/>
      <geom name="wp_plate_1" type="box" size="0.020 0.0095 0.003" pos="0 0 -0.008" material="steel_mat" mass="0.025"/>
      <geom name="wp_plate_2" type="box" size="0.020 0.0095 0.003" pos="0 0 -0.002" material="steel_dark_mat" mass="0.025"/>
      <geom name="wp_plate_3" type="box" size="0.020 0.0095 0.003" pos="0 0 0.004" material="steel_mat" mass="0.025"/>
      <geom name="wp_plate_4" type="box" size="0.020 0.0095 0.003" pos="0 0 0.010" material="steel_dark_mat" mass="0.025"/>
      <geom name="wp_plate_top" type="box" size="0.020 0.0095 0.004" pos="0 0 0.017" material="steel_mat" mass="0.025"/>

      <!-- Corner Rivets -->
      <geom name="wp_rivet_fl" type="cylinder" size="0.0016 0.020" pos="-0.016 -0.007 0" material="rivet_mat"/>
      <geom name="wp_rivet_fr" type="cylinder" size="0.0016 0.020" pos="0.016 -0.007 0" material="rivet_mat"/>
      <geom name="wp_rivet_bl" type="cylinder" size="0.0016 0.020" pos="-0.016 0.007 0" material="rivet_mat"/>
      <geom name="wp_rivet_br" type="cylinder" size="0.0016 0.020" pos="0.016 0.007 0" material="rivet_mat"/>

      <!-- Keyway cylinder at bottom -->
      <geom name="wp_keyway" type="cylinder" size="0.0055 0.001" pos="0 0 -0.0215" material="brass_mat"/>

      <!-- Hardened Steel Shackle: 7mm diameter rod, popped and rotated open -->
      <body name="wp_shackle" pos="0 0 0">
        <joint name="wp_shackle_pop" type="slide" axis="0 0 1" range="0 0.015"/>
        <joint name="wp_shackle_rot" type="hinge" axis="0 0 1" range="-90 90" pos="-0.0115 0 0.021"/>
        <geom name="wp_shackle_leg_l" type="cylinder" size="0.0035 0.010" pos="-0.0115 0 0.029" material="chrome_mat" mass="0.015"/>
        <geom name="wp_shackle_leg_r" type="cylinder" size="0.0035 0.004" pos="0.0115 0 0.025" material="chrome_mat" mass="0.010"/>
        <geom name="wp_shackle_arch_l" type="capsule" fromto="-0.0115 0 0.038 -0.008 0 0.046" size="0.0035" material="chrome_mat" mass="0.005"/>
        <geom name="wp_shackle_arch_top" type="capsule" fromto="-0.008 0 0.046 0.008 0 0.046" size="0.0035" material="chrome_mat" mass="0.005"/>
        <geom name="wp_shackle_arch_r" type="capsule" fromto="0.008 0 0.046 0.0115 0 0.038" size="0.0035" material="chrome_mat" mass="0.005"/>
      </body>

      <!-- Spring Steel Tension Wrench -->
      <body name="wp_tension_wrench" pos="0 0 0">
        <joint name="tool_tx" type="slide" axis="1 0 0" range="-0.10 0.10"/>
        <joint name="tool_ty" type="slide" axis="0 1 0" range="-0.10 0.10"/>
        <joint name="tool_tz" type="slide" axis="0 0 1" range="-0.10 0.10"/>
        <joint name="tool_rot_x" type="hinge" axis="1 0 0" range="-180 180"/>
        <joint name="tool_rot_y" type="hinge" axis="0 1 0" range="-180 180"/>
        <joint name="tool_rot_z" type="hinge" axis="0 0 1" range="-180 180"/>
        <!-- Tension wrench head inside keyway and long lever arm -->
        <geom name="tool_head" type="box" size="0.0015 0.006 0.001" pos="0 0 -0.022" material="tool_mat" mass="0.002"/>
        <geom name="tool_shaft" type="capsule" fromto="0 -0.004 -0.022 0.035 -0.025 -0.018" size="0.0012" material="tool_mat" mass="0.008"/>
      </body>
    </body>

    <!-- ================================================================= -->
    <!-- LEFT HAND (Biomimetic Human Arm & 5-Finger Articulated Hand)       -->
    <!-- Chirality: Thumb is at +X (medial when palm faces -Z/inward)      -->
    <!-- ================================================================= -->
    <body name="lh_arm_root" pos="-0.12 -0.05 0.02">
      <joint name="lh_root_tx" type="slide" axis="1 0 0" range="-0.30 0.30"/>
      <joint name="lh_root_ty" type="slide" axis="0 1 0" range="-0.30 0.30"/>
      <joint name="lh_root_tz" type="slide" axis="0 0 1" range="-0.20 0.20"/>
      <joint name="lh_root_yaw" type="hinge" axis="0 0 1" range="-120 120"/>
      <joint name="lh_root_pitch" type="hinge" axis="1 0 0" range="-90 90"/>
      <joint name="lh_root_roll" type="hinge" axis="0 1 0" range="-180 180"/>

      <!-- Muscular Forearm: Proximal to Distal Taper (Elbow to Wrist) -->
      <!-- Entering along +Y direction, length 20 cm -->
      <geom name="lh_forearm_prox" type="capsule" fromto="0 -0.20 0  0 -0.10 0" size="0.026" material="skin_mat"/>
      <geom name="lh_forearm_dist" type="capsule" fromto="0 -0.10 0  0 -0.02 0" size="0.021" material="skin_mat"/>
      <!-- Forearm muscular bellies (Radius & Ulna muscle bulges) -->
      <geom name="lh_forearm_rad" type="capsule" fromto="0.008 -0.16 0.002  0.005 -0.05 0.002" size="0.016" material="skin_mat"/>
      <geom name="lh_forearm_uln" type="capsule" fromto="-0.008 -0.16 -0.002 -0.005 -0.05 -0.002" size="0.015" material="skin_mat"/>

      <!-- Wrist (Carpus Base) -->
      <body name="lh_wrist" pos="0 0 0">
        <joint name="lh_wrist_pitch" type="hinge" axis="1 0 0" range="-60 60"/>
        <joint name="lh_wrist_yaw" type="hinge" axis="0 0 1" range="-30 30"/>
        <joint name="lh_wrist_roll" type="hinge" axis="0 1 0" range="-35 35"/>

        <!-- Carpal Bridge: 42mm wide transverse oval -->
        <geom name="lh_carpus_geom" type="ellipsoid" size="0.021 0.012 0.014" pos="0 0.012 0" material="skin_mat"/>

        <!-- Palm Core: Volumetric fleshy metacarpal slab (eliminates hollow gaps!) -->
        <geom name="lh_palm_center" type="box" size="0.018 0.024 0.011" pos="0 0.040 -0.001" material="skin_palm_mat"/>
        <!-- Thenar Eminence (Thumb base muscle cushion) -->
        <geom name="lh_thenar_pad" type="ellipsoid" size="0.013 0.019 0.012" pos="0.014 0.034 -0.006" material="skin_palm_mat"/>
        <!-- Hypothenar Eminence (Pinky edge muscle cushion) -->
        <geom name="lh_hypothenar_pad" type="ellipsoid" size="0.010 0.024 0.010" pos="-0.014 0.038 -0.004" material="skin_palm_mat"/>
        <!-- Distal Knuckle Arch Pad (Across MCP knuckles) -->
        <geom name="lh_knuckle_arch" type="capsule" fromto="0.016 0.065 0.001 -0.015 0.060 -0.001" size="0.010" material="skin_knuckle_mat"/>

        <!-- ------------------------------------------------------------- -->
        <!-- THUMB (Digit I): Opposable Trapeziometacarpal Saddle Kinematics-->
        <!-- Positioned at radial-palmar edge, rotated into opposition     -->
        <!-- ------------------------------------------------------------- -->
        <body name="lh_th_base" pos="0.016 0.026 -0.004">
          <!-- CMC Joint: Abduction + Palmar Opposition -->
          <joint name="lh_th_cmc_abd" type="hinge" axis="0 1 0" range="-20 60"/>
          <joint name="lh_th_cmc_opp" type="hinge" axis="-1 0 1" range="-10 65"/>
          <!-- Metacarpal I capsule: robust muscular ray -->
          <geom name="lh_th_mc" type="capsule" fromto="0 0 0  0.010 0.028 -0.008" size="0.009" material="skin_mat"/>

          <body name="lh_th_prox" pos="0.010 0.028 -0.008">
            <joint name="lh_th_mcp" type="hinge" axis="-1 0 0" range="-10 75"/>
            <!-- Proximal Phalanx -->
            <geom name="lh_th_prox_g" type="capsule" fromto="0 0 0  0.005 0.024 -0.006" size="0.008" material="skin_mat"/>

            <body name="lh_th_dist" pos="0.005 0.024 -0.006">
              <joint name="lh_th_ip" type="hinge" axis="-1 0 0" range="0 85"/>
              <!-- Distal Phalanx & Fleshy Pulp -->
              <geom name="lh_th_dist_g" type="capsule" fromto="0 0 0  0.003 0.018 -0.004" size="0.0075" material="skin_mat"/>
              <geom name="lh_th_pulp" type="ellipsoid" size="0.0065 0.008 0.0055" pos="0.003 0.014 -0.006" material="skin_palm_mat"/>
              <geom name="lh_th_nail" type="cylinder" size="0.0045 0.001" pos="0.003 0.014 -0.001" euler="90 0 0" material="nail_mat"/>
            </body>
          </body>
        </body>

        <!-- ------------------------------------------------------------- -->
        <!-- INDEX FINGER (Digit II)                                       -->
        <!-- ------------------------------------------------------------- -->
        <body name="lh_idx_mcp_b" pos="0.014 0.065 0">
          <joint name="lh_idx_mcp_spread" type="hinge" axis="0 0 1" range="-20 20"/>
          <joint name="lh_idx_mcp_flex" type="hinge" axis="-1 0 0" range="0 95"/>
          <geom name="lh_idx_prox_g" type="capsule" fromto="0 0 0  0 0.038 0" size="0.0075" material="skin_mat"/>

          <body name="lh_idx_pip_b" pos="0 0.038 0">
            <joint name="lh_idx_pip" type="hinge" axis="-1 0 0" range="0 105"/>
            <geom name="lh_idx_med_g" type="capsule" fromto="0 0 0  0 0.024 0" size="0.0068" material="skin_mat"/>

            <body name="lh_idx_dip_b" pos="0 0.024 0">
              <joint name="lh_idx_dip" type="hinge" axis="-1 0 0" range="0 85"/>
              <geom name="lh_idx_dist_g" type="capsule" fromto="0 0 0  0 0.018 0" size="0.0062" material="skin_mat"/>
              <geom name="lh_idx_pulp" type="ellipsoid" size="0.0055 0.0075 0.005" pos="0 0.014 -0.002" material="skin_palm_mat"/>
              <geom name="lh_idx_nail" type="cylinder" size="0.004 0.001" pos="0 0.014 0.0045" euler="90 0 0" material="nail_mat"/>
            </body>
          </body>
        </body>

        <!-- ------------------------------------------------------------- -->
        <!-- MIDDLE FINGER (Digit III - Longest)                          -->
        <!-- ------------------------------------------------------------- -->
        <body name="lh_mid_mcp_b" pos="0.004 0.068 0.001">
          <joint name="lh_mid_mcp_spread" type="hinge" axis="0 0 1" range="-15 15"/>
          <joint name="lh_mid_mcp_flex" type="hinge" axis="-1 0 0" range="0 95"/>
          <geom name="lh_mid_prox_g" type="capsule" fromto="0 0 0  0 0.042 0" size="0.0078" material="skin_mat"/>

          <body name="lh_mid_pip_b" pos="0 0.042 0">
            <joint name="lh_mid_pip" type="hinge" axis="-1 0 0" range="0 105"/>
            <geom name="lh_mid_med_g" type="capsule" fromto="0 0 0  0 0.026 0" size="0.0070" material="skin_mat"/>

            <body name="lh_mid_dip_b" pos="0 0.026 0">
              <joint name="lh_mid_dip" type="hinge" axis="-1 0 0" range="0 85"/>
              <geom name="lh_mid_dist_g" type="capsule" fromto="0 0 0  0 0.019 0" size="0.0064" material="skin_mat"/>
              <geom name="lh_mid_pulp" type="ellipsoid" size="0.0056 0.008 0.005" pos="0 0.015 -0.002" material="skin_palm_mat"/>
              <geom name="lh_mid_nail" type="cylinder" size="0.0042 0.001" pos="0 0.015 0.0048" euler="90 0 0" material="nail_mat"/>
            </body>
          </body>
        </body>

        <!-- ------------------------------------------------------------- -->
        <!-- RING FINGER (Digit IV)                                        -->
        <!-- ------------------------------------------------------------- -->
        <body name="lh_rng_mcp_b" pos="-0.005 0.066 0">
          <joint name="lh_rng_mcp_spread" type="hinge" axis="0 0 1" range="-15 15"/>
          <joint name="lh_rng_mcp_flex" type="hinge" axis="-1 0 0" range="0 95"/>
          <geom name="lh_rng_prox_g" type="capsule" fromto="0 0 0  0 0.037 0" size="0.0073" material="skin_mat"/>

          <body name="lh_rng_pip_b" pos="0 0.037 0">
            <joint name="lh_rng_pip" type="hinge" axis="-1 0 0" range="0 105"/>
            <geom name="lh_rng_med_g" type="capsule" fromto="0 0 0  0 0.023 0" size="0.0066" material="skin_mat"/>

            <body name="lh_rng_dip_b" pos="0 0.023 0">
              <joint name="lh_rng_dip" type="hinge" axis="-1 0 0" range="0 85"/>
              <geom name="lh_rng_dist_g" type="capsule" fromto="0 0 0  0 0.018 0" size="0.0060" material="skin_mat"/>
              <geom name="lh_rng_pulp" type="ellipsoid" size="0.0052 0.0075 0.0048" pos="0 0.014 -0.002" material="skin_palm_mat"/>
              <geom name="lh_rng_nail" type="cylinder" size="0.0038 0.001" pos="0 0.014 0.0044" euler="90 0 0" material="nail_mat"/>
            </body>
          </body>
        </body>

        <!-- ------------------------------------------------------------- -->
        <!-- PINKY FINGER (Digit V)                                        -->
        <!-- ------------------------------------------------------------- -->
        <body name="lh_pnk_mcp_b" pos="-0.014 0.060 -0.002">
          <joint name="lh_pnk_mcp_spread" type="hinge" axis="0 0 1" range="-20 15"/>
          <joint name="lh_pnk_mcp_flex" type="hinge" axis="-1 0 0" range="0 95"/>
          <geom name="lh_pnk_prox_g" type="capsule" fromto="0 0 0  0 0.030 0" size="0.0066" material="skin_mat"/>

          <body name="lh_pnk_pip_b" pos="0 0.030 0">
            <joint name="lh_pnk_pip" type="hinge" axis="-1 0 0" range="0 105"/>
            <geom name="lh_pnk_med_g" type="capsule" fromto="0 0 0  0 0.018 0" size="0.0060" material="skin_mat"/>

            <body name="lh_pnk_dip_b" pos="0 0.018 0">
              <joint name="lh_pnk_dip" type="hinge" axis="-1 0 0" range="0 85"/>
              <geom name="lh_pnk_dist_g" type="capsule" fromto="0 0 0  0 0.015 0" size="0.0055" material="skin_mat"/>
              <geom name="lh_pnk_pulp" type="ellipsoid" size="0.0048 0.0065 0.0045" pos="0 0.012 -0.002" material="skin_palm_mat"/>
              <geom name="lh_pnk_nail" type="cylinder" size="0.0035 0.001" pos="0 0.012 0.0040" euler="90 0 0" material="nail_mat"/>
            </body>
          </body>
        </body>

      </body>
    </body>

    <!-- ================================================================= -->
    <!-- RIGHT HAND (Biomimetic Human Arm & 5-Finger Hand, Mirrored)       -->
    <!-- Chirality: Thumb is at -X (medial when palm faces -Z/inward)      -->
    <!-- ================================================================= -->
    <body name="rh_arm_root" pos="0.12 -0.05 0.02">
      <joint name="rh_root_tx" type="slide" axis="1 0 0" range="-0.30 0.30"/>
      <joint name="rh_root_ty" type="slide" axis="0 1 0" range="-0.30 0.30"/>
      <joint name="rh_root_tz" type="slide" axis="0 0 1" range="-0.20 0.20"/>
      <joint name="rh_root_yaw" type="hinge" axis="0 0 1" range="-120 120"/>
      <joint name="rh_root_pitch" type="hinge" axis="1 0 0" range="-90 90"/>
      <joint name="rh_root_roll" type="hinge" axis="0 1 0" range="-180 180"/>

      <!-- Muscular Forearm -->
      <geom name="rh_forearm_prox" type="capsule" fromto="0 -0.20 0  0 -0.10 0" size="0.026" material="skin_mat"/>
      <geom name="rh_forearm_dist" type="capsule" fromto="0 -0.10 0  0 -0.02 0" size="0.021" material="skin_mat"/>
      <geom name="rh_forearm_rad" type="capsule" fromto="-0.008 -0.16 0.002  -0.005 -0.05 0.002" size="0.016" material="skin_mat"/>
      <geom name="rh_forearm_uln" type="capsule" fromto="0.008 -0.16 -0.002 0.005 -0.05 -0.002" size="0.015" material="skin_mat"/>

      <!-- Wrist (Carpus Base) -->
      <body name="rh_wrist" pos="0 0 0">
        <joint name="rh_wrist_pitch" type="hinge" axis="1 0 0" range="-60 60"/>
        <joint name="rh_wrist_yaw" type="hinge" axis="0 0 1" range="-30 30"/>
        <joint name="rh_wrist_roll" type="hinge" axis="0 1 0" range="-35 35"/>

        <!-- Carpal Bridge -->
        <geom name="rh_carpus_geom" type="ellipsoid" size="0.021 0.012 0.014" pos="0 0.012 0" material="skin_mat"/>

        <!-- Palm Core -->
        <geom name="rh_palm_center" type="box" size="0.018 0.024 0.011" pos="0 0.040 -0.001" material="skin_palm_mat"/>
        <!-- Thenar Eminence (Thumb base, -X for right hand) -->
        <geom name="rh_thenar_pad" type="ellipsoid" size="0.013 0.019 0.012" pos="-0.014 0.034 -0.006" material="skin_palm_mat"/>
        <!-- Hypothenar Eminence (+X for right hand) -->
        <geom name="rh_hypothenar_pad" type="ellipsoid" size="0.010 0.024 0.010" pos="0.014 0.038 -0.004" material="skin_palm_mat"/>
        <!-- Distal Knuckle Arch Pad -->
        <geom name="rh_knuckle_arch" type="capsule" fromto="-0.016 0.065 0.001 0.015 0.060 -0.001" size="0.010" material="skin_knuckle_mat"/>

        <!-- THUMB (Digit I, -X radial side) -->
        <body name="rh_th_base" pos="-0.016 0.026 -0.004">
          <joint name="rh_th_cmc_abd" type="hinge" axis="0 -1 0" range="-20 60"/>
          <joint name="rh_th_cmc_opp" type="hinge" axis="1 0 1" range="-10 65"/>
          <geom name="rh_th_mc" type="capsule" fromto="0 0 0  -0.010 0.028 -0.008" size="0.009" material="skin_mat"/>

          <body name="rh_th_prox" pos="-0.010 0.028 -0.008">
            <joint name="rh_th_mcp" type="hinge" axis="-1 0 0" range="-10 75"/>
            <geom name="rh_th_prox_g" type="capsule" fromto="0 0 0  -0.005 0.024 -0.006" size="0.008" material="skin_mat"/>

            <body name="rh_th_dist" pos="-0.005 0.024 -0.006">
              <joint name="rh_th_ip" type="hinge" axis="-1 0 0" range="0 85"/>
              <geom name="rh_th_dist_g" type="capsule" fromto="0 0 0  -0.003 0.018 -0.004" size="0.0075" material="skin_mat"/>
              <geom name="rh_th_pulp" type="ellipsoid" size="0.0065 0.008 0.0055" pos="-0.003 0.014 -0.006" material="skin_palm_mat"/>
              <geom name="rh_th_nail" type="cylinder" size="0.0045 0.001" pos="-0.003 0.014 -0.001" euler="90 0 0" material="nail_mat"/>
            </body>
          </body>
        </body>

        <!-- INDEX FINGER (Digit II) -->
        <body name="rh_idx_mcp_b" pos="-0.014 0.065 0">
          <joint name="rh_idx_mcp_spread" type="hinge" axis="0 0 -1" range="-20 20"/>
          <joint name="rh_idx_mcp_flex" type="hinge" axis="-1 0 0" range="0 95"/>
          <geom name="rh_idx_prox_g" type="capsule" fromto="0 0 0  0 0.038 0" size="0.0075" material="skin_mat"/>

          <body name="rh_idx_pip_b" pos="0 0.038 0">
            <joint name="rh_idx_pip" type="hinge" axis="-1 0 0" range="0 105"/>
            <geom name="rh_idx_med_g" type="capsule" fromto="0 0 0  0 0.024 0" size="0.0068" material="skin_mat"/>

            <body name="rh_idx_dip_b" pos="0 0.024 0">
              <joint name="rh_idx_dip" type="hinge" axis="-1 0 0" range="0 85"/>
              <geom name="rh_idx_dist_g" type="capsule" fromto="0 0 0  0 0.018 0" size="0.0062" material="skin_mat"/>
              <geom name="rh_idx_pulp" type="ellipsoid" size="0.0055 0.0075 0.005" pos="0 0.014 -0.002" material="skin_palm_mat"/>
              <geom name="rh_idx_nail" type="cylinder" size="0.004 0.001" pos="0 0.014 0.0045" euler="90 0 0" material="nail_mat"/>
            </body>
          </body>
        </body>

        <!-- MIDDLE FINGER (Digit III) -->
        <body name="rh_mid_mcp_b" pos="-0.004 0.068 0.001">
          <joint name="rh_mid_mcp_spread" type="hinge" axis="0 0 -1" range="-15 15"/>
          <joint name="rh_mid_mcp_flex" type="hinge" axis="-1 0 0" range="0 95"/>
          <geom name="rh_mid_prox_g" type="capsule" fromto="0 0 0  0 0.042 0" size="0.0078" material="skin_mat"/>

          <body name="rh_mid_pip_b" pos="0 0.042 0">
            <joint name="rh_mid_pip" type="hinge" axis="-1 0 0" range="0 105"/>
            <geom name="rh_mid_med_g" type="capsule" fromto="0 0 0  0 0.026 0" size="0.0070" material="skin_mat"/>

            <body name="rh_mid_dip_b" pos="0 0.026 0">
              <joint name="rh_mid_dip" type="hinge" axis="-1 0 0" range="0 85"/>
              <geom name="rh_mid_dist_g" type="capsule" fromto="0 0 0  0 0.019 0" size="0.0064" material="skin_mat"/>
              <geom name="rh_mid_pulp" type="ellipsoid" size="0.0056 0.008 0.005" pos="0 0.015 -0.002" material="skin_palm_mat"/>
              <geom name="rh_mid_nail" type="cylinder" size="0.0042 0.001" pos="0 0.015 0.0048" euler="90 0 0" material="nail_mat"/>
            </body>
          </body>
        </body>

        <!-- RING FINGER (Digit IV) -->
        <body name="rh_rng_mcp_b" pos="0.005 0.066 0">
          <joint name="rh_rng_mcp_spread" type="hinge" axis="0 0 -1" range="-15 15"/>
          <joint name="rh_rng_mcp_flex" type="hinge" axis="-1 0 0" range="0 95"/>
          <geom name="rh_rng_prox_g" type="capsule" fromto="0 0 0  0 0.037 0" size="0.0073" material="skin_mat"/>

          <body name="rh_rng_pip_b" pos="0 0.037 0">
            <joint name="rh_rng_pip" type="hinge" axis="-1 0 0" range="0 105"/>
            <geom name="rh_rng_med_g" type="capsule" fromto="0 0 0  0 0.023 0" size="0.0066" material="skin_mat"/>

            <body name="rh_rng_dip_b" pos="0 0.023 0">
              <joint name="rh_rng_dip" type="hinge" axis="-1 0 0" range="0 85"/>
              <geom name="rh_rng_dist_g" type="capsule" fromto="0 0 0  0 0.018 0" size="0.0060" material="skin_mat"/>
              <geom name="rh_rng_pulp" type="ellipsoid" size="0.0052 0.0075 0.0048" pos="0 0.014 -0.002" material="skin_palm_mat"/>
              <geom name="rh_rng_nail" type="cylinder" size="0.0038 0.001" pos="0 0.014 0.0044" euler="90 0 0" material="nail_mat"/>
            </body>
          </body>
        </body>

        <!-- PINKY FINGER (Digit V) -->
        <body name="rh_pnk_mcp_b" pos="0.014 0.060 -0.002">
          <joint name="rh_pnk_mcp_spread" type="hinge" axis="0 0 -1" range="-15 20"/>
          <joint name="rh_pnk_mcp_flex" type="hinge" axis="-1 0 0" range="0 95"/>
          <geom name="rh_pnk_prox_g" type="capsule" fromto="0 0 0  0 0.030 0" size="0.0066" material="skin_mat"/>

          <body name="rh_pnk_pip_b" pos="0 0.030 0">
            <joint name="rh_pnk_pip" type="hinge" axis="-1 0 0" range="0 105"/>
            <geom name="rh_pnk_med_g" type="capsule" fromto="0 0 0  0 0.018 0" size="0.0060" material="skin_mat"/>

            <body name="rh_pnk_dip_b" pos="0 0.018 0">
              <joint name="rh_pnk_dip" type="hinge" axis="-1 0 0" range="0 85"/>
              <geom name="rh_pnk_dist_g" type="capsule" fromto="0 0 0  0 0.015 0" size="0.0055" material="skin_mat"/>
              <geom name="rh_pnk_pulp" type="ellipsoid" size="0.0048 0.0065 0.0045" pos="0 0.012 -0.002" material="skin_palm_mat"/>
              <geom name="rh_pnk_nail" type="cylinder" size="0.0035 0.001" pos="0 0.012 0.0040" euler="90 0 0" material="nail_mat"/>
            </body>
          </body>
        </body>

      </body>
    </body>
  </worldbody>
</mujoco>
"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(xml_content.strip())
    print(f"Generated canonical MJCF XML at {output_path}")

if __name__ == "__main__":
    generate_canonical_mjcf()
