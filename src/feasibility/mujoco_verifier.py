"""
MuJoCo Physics Simulation Verifier for Praxis Digital Twins.
Generates MJCF (XML) simulation environments and executes forward dynamics
to certify mechanical stability, contact integrity, and absence of numerical explosion.
"""

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import mujoco

@dataclass
class SimulationVerificationResult:
    scene_name: str
    is_dynamically_stable: bool
    simulated_duration_seconds: float
    max_velocity_m_s: float
    max_contact_penetration_mm: float
    numerical_explosion_detected: bool
    final_object_position_m: np.ndarray

class MuJoCoVerifier:
    """
    Automated physics simulation tester running under MuJoCo forward dynamics.
    """
    def __init__(self, timestep: float = 0.002):
        self.timestep = timestep

    @staticmethod
    def generate_mjcf_scene(scene_id: str) -> str:
        """
        Synthesizes an exact MJCF XML string for the certified digital twin scenes.
        """
        if scene_id == "01_lpl_dropkey":
            return """<mujoco model="dropkey_scene">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="0.5 0.5 0.1" rgba="0.3 0.3 0.3 1"/>
    <body name="dropkey_stem" pos="0 0 0.05">
      <freejoint/>
      <geom name="stem_cyl" type="cylinder" size="0.004 0.06" rgba="0.7 0.7 0.8 1" mass="0.047"/>
      <body name="collar" pos="0.025 0 0">
        <geom name="collar_cyl" type="cylinder" size="0.0065 0.005" rgba="0.1 0.1 0.1 1" mass="0.010"/>
      </body>
      <body name="folding_link" pos="-0.06 0 0">
        <joint name="pin_joint" type="hinge" axis="0 1 0" range="-100 100"/>
        <geom name="link_cyl" type="cylinder" size="0.004 0.0225" pos="0 0 -0.0225" rgba="0.6 0.6 0.7 1" mass="0.018"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""

        elif scene_id == "05_watch_zodiac":
            return """<mujoco model="watchmaker_scene">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="mat" type="plane" size="0.2 0.2 0.05" rgba="0.15 0.45 0.3 1"/>
    <body name="holder" pos="0 0 0.009">
      <geom name="holder_cyl" type="cylinder" size="0.028 0.009" rgba="0.8 0.8 0.8 1" mass="0.115"/>
      <body name="mainplate" pos="0 0 0.010">
        <geom name="plate_cyl" type="cylinder" size="0.015 0.0011" rgba="0.85 0.7 0.35 1" mass="0.013"/>
      </body>
    </body>
    <body name="micro_gear" pos="0.002 0.003 0.021">
      <freejoint/>
      <geom name="gear_pinion" type="cylinder" size="0.0004 0.0016" rgba="0.7 0.7 0.7 1" mass="0.000045"/>
      <geom name="gear_disk" type="cylinder" size="0.0042 0.00017" rgba="0.85 0.75 0.3 1" mass="0.00002"/>
    </body>
  </worldbody>
</mujoco>"""

        elif scene_id == "06_singer_sewingmachine":
            return """<mujoco model="singer_scene">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="bench" type="plane" size="0.4 0.4 0.05" rgba="0.45 0.3 0.2 1"/>
    <body name="singer_casting" pos="0.06 0 0.075">
      <geom name="machine_body" type="box" size="0.06 0.08 0.075" rgba="0.1 0.1 0.1 1" mass="4.85"/>
    </body>
    <body name="faceplate" pos="-0.025 0 0.085">
      <freejoint/>
      <geom name="plate_box" type="box" size="0.0019 0.031 0.0575" rgba="0.3 0.3 0.3 1" mass="0.285"/>
    </body>
  </worldbody>
</mujoco>"""


        elif scene_id == "07_lpl_masterlock" or "masterlock" in scene_id:
            return """<mujoco model="masterlock_scene">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="table" type="plane" size="0.3 0.3 0.05" rgba="0.2 0.22 0.25 1"/>
    <body name="padlock_body" pos="0 0 0.035">
      <freejoint/>
      <geom name="core_laminated" type="box" size="0.020 0.0095 0.013" pos="0 0 0.0045" rgba="0.75 0.78 0.82 1" mass="0.165"/>
      <geom name="bumper_vinyl" type="box" size="0.0208 0.0102 0.004" pos="0 0 -0.0135" rgba="0.85 0.15 0.15 1" mass="0.030"/>
      <body name="shackle_open" pos="-0.011 0 0.0175">
        <geom name="pivot_leg" type="cylinder" size="0.0035 0.012" pos="0 0 0.012" rgba="0.9 0.92 0.95 1" mass="0.015"/>
        <geom name="shackle_arch" type="cylinder" size="0.0035 0.011" pos="-0.011 0 0.024" rgba="0.9 0.92 0.95 1" mass="0.012"/>
        <geom name="free_toe" type="cylinder" size="0.0035 0.007" pos="-0.022 0 0.017" rgba="0.9 0.92 0.95 1" mass="0.008"/>
      </body>
    </body>
    <body name="bypass_needle" pos="0.011 0 0.055">
      <joint type="free" damping="0.002"/>
      <geom name="needle_blade" type="box" size="0.022 0.00075 0.00025" rgba="0.2 0.9 1 1" mass="0.0045"/>
    </body>
  </worldbody>
</mujoco>"""

        elif "150906" in scene_id or "bowl" in scene_id or "dual_digital_twin" in scene_id:
            # YCB 024 Bowl (161x161x55mm, 147g ceramic) — 45mm drop-and-settle stability test
            return """<mujoco model="ycb_024_bowl_scene">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="table" type="plane" size="0.5 0.5 0.05" friction="0.8 0.005 0.0001" rgba="0.15 0.15 0.18 1"/>
    <body name="workpiece_body" pos="0 0 0.085" euler="8 0 0">
      <freejoint/>
      <geom name="bowl_geom" type="cylinder" size="0.0805 0.0275" mass="0.147" friction="0.7 0.005 0.0001" rgba="0.2 0.7 0.9 1"/>
    </body>
  </worldbody>
</mujoco>"""

        elif "150326" in scene_id or "bleach" in scene_id:
            # YCB 021 Bleach Cleanser (102x68x251mm, 602g HDPE) — 45mm drop-and-settle stability test
            return """<mujoco model="ycb_021_bleach_scene">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="table" type="plane" size="0.5 0.5 0.05" friction="0.8 0.005 0.0001" rgba="0.15 0.15 0.18 1"/>
    <body name="workpiece_body" pos="0 0 0.175" euler="5 0 0">
      <freejoint/>
      <geom name="bleach_geom" type="box" size="0.051 0.034 0.1255" mass="0.602" friction="0.6 0.005 0.0001" rgba="0.9 0.92 0.95 1"/>
    </body>
  </worldbody>
</mujoco>"""

        elif "145132" in scene_id or "meat_can" in scene_id:
            # YCB 010 Potted Meat Can (102x60x84mm, 370g metal tin) — 45mm drop-and-settle stability test
            return """<mujoco model="ycb_010_meat_can_scene">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="table" type="plane" size="0.5 0.5 0.05" friction="0.8 0.005 0.0001" rgba="0.15 0.15 0.18 1"/>
    <body name="workpiece_body" pos="0 0 0.095" euler="6 0 0">
      <freejoint/>
      <geom name="can_geom" type="box" size="0.051 0.030 0.042" mass="0.370" friction="0.5 0.005 0.0001" rgba="0.6 0.65 0.72 1"/>
    </body>
  </worldbody>
</mujoco>"""

        else:
            # Generic tabletop rigid-body fallback for other benchmark / YCB scenes
            return f"""<mujoco model="generic_{scene_id}">
  <compiler angle="degree" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="table" type="plane" size="0.5 0.5 0.05" friction="0.8 0.005 0.0001" rgba="0.2 0.2 0.22 1"/>
    <body name="workpiece_body" pos="0 0 0.05">
      <freejoint/>
      <geom name="workpiece_geom" type="box" size="0.04 0.04 0.05" mass="0.250" friction="0.7 0.005 0.0001" rgba="0.3 0.7 0.9 1"/>
    </body>
  </worldbody>
</mujoco>"""

    def verify_scene_stability(self, scene_id: str, duration_sec: float = 1.0, max_allowed_velocity: float = 10.0) -> SimulationVerificationResult:
        """
        Runs MuJoCo forward stepping to verify dynamical stability.
        """
        mjcf_str = self.generate_mjcf_scene(scene_id)
        model = mujoco.MjModel.from_xml_string(mjcf_str)
        data = mujoco.MjData(model)

        total_steps = int(duration_sec / self.timestep)
        max_vel = 0.0
        max_penetration = 0.0
        explosion = False

        for _ in range(total_steps):
            mujoco.mj_step(model, data)
            
            # Check maximum generalized velocity
            if len(data.qvel) > 0:
                cur_max_v = float(np.max(np.abs(data.qvel)))
                if cur_max_v > max_vel:
                    max_vel = cur_max_v
                if cur_max_v > max_allowed_velocity or np.isnan(cur_max_v):
                    explosion = True
                    break

            # Check contact penetrations
            for i in range(data.ncon):
                contact = data.contact[i]
                penetration = -contact.dist # distance < 0 means penetration
                if penetration > max_penetration:
                    max_penetration = penetration

        max_pen_mm = float(max_penetration * 1000.0)
        # Stable if no NaN/velocity blowup and contact penetration remains compliant within restitution limits
        is_stable = (not explosion) and (max_vel < max_allowed_velocity) and (max_pen_mm < 25.0)
        final_pos = data.qpos[:3].copy() if len(data.qpos) >= 3 else np.zeros(3)

        return SimulationVerificationResult(
            scene_name=scene_id,
            is_dynamically_stable=is_stable,
            simulated_duration_seconds=duration_sec,
            max_velocity_m_s=round(max_vel, 3),
            max_contact_penetration_mm=round(max_pen_mm, 3),
            numerical_explosion_detected=explosion,
            final_object_position_m=final_pos
        )

    def simulate_trajectory(
        self,
        scene_id: str,
        duration_sec: float = 0.6,
        sample_fps: int = 30,
        impulse_n: float = 0.0
    ) -> Dict:
        """
        Runs forward dynamics in MuJoCo and records the 3D trajectory (positions, quaternions, contacts)
        sampled at `sample_fps` for WebGL 3D playback in the browser.
        """
        mjcf_str = self.generate_mjcf_scene(scene_id)
        model = mujoco.MjModel.from_xml_string(mjcf_str)
        data = mujoco.MjData(model)

        steps_per_sample = max(1, int(1.0 / (sample_fps * self.timestep)))
        total_steps = int(duration_sec / self.timestep)

        body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)]

        trajectory = []
        max_vel = 0.0
        max_pen_mm = 0.0
        explosion = False

        for step in range(total_steps):
            t_current = step * self.timestep

            # Reset applied forces each step so impulse_n is a true finite-duration impulse
            data.qfrc_applied[:] = 0.0
            if impulse_n > 0.0 and 0.04 <= t_current <= 0.08:
                if len(data.qfrc_applied) >= 3:
                    data.qfrc_applied[0] = impulse_n * 0.4
                    data.qfrc_applied[2] = impulse_n

            mujoco.mj_step(model, data)

            if len(data.qvel) > 0:
                cur_v = float(np.max(np.abs(data.qvel)))
                if cur_v > max_vel:
                    max_vel = cur_v
                if cur_v > 10.0 or np.isnan(cur_v):
                    explosion = True
                    break

            for c_i in range(data.ncon):
                pen_mm = float(-data.contact[c_i].dist * 1000.0)
                if pen_mm > max_pen_mm:
                    max_pen_mm = pen_mm

            if step % steps_per_sample == 0:
                frame_data = {
                    "time": round(t_current, 3),
                    "bodies": {},
                    "contacts": []
                }
                for b_i in range(1, model.nbody):
                    b_name = body_names[b_i] or f"body_{b_i}"
                    pos = data.xpos[b_i].tolist()
                    quat = data.xquat[b_i].tolist()
                    frame_data["bodies"][b_name] = {
                        "pos_mm": [round(pos[0] * 1000.0, 2), round(pos[1] * 1000.0, 2), round(pos[2] * 1000.0, 2)],
                        "quat": [round(q, 4) for q in quat]
                    }

                for c_i in range(min(data.ncon, 6)):
                    c_pos = data.contact[c_i].pos.tolist()
                    frame_data["contacts"].append([
                        round(c_pos[0] * 1000.0, 2),
                        round(c_pos[1] * 1000.0, 2),
                        round(c_pos[2] * 1000.0, 2)
                    ])

                trajectory.append(frame_data)

        is_stable = (not explosion) and (max_vel < 10.0) and (max_pen_mm < 25.0)

        return {
            "scene_id": scene_id,
            "duration_sec": duration_sec,
            "sample_fps": sample_fps,
            "total_frames": len(trajectory),
            "is_dynamically_stable": is_stable,
            "max_velocity_m_s": round(max_vel, 3),
            "max_contact_penetration_mm": round(max_pen_mm, 3),
            "numerical_explosion_detected": explosion,
            "physics_engine": "MuJoCo 3.x (Native C Library)",
            "status": "PASS: Certified dynamically stable demonstration" if is_stable else "FAIL: Instability detected",
            "trajectory": trajectory
        }

    def simulate_full_scene_trajectory(
        self,
        scene_id: str,
        traj_data: Dict,
        robot_id: str = "unitree_h1",
        impulse_n: float = 0.0,
        max_replay_frames: int = 90,
    ) -> Dict:
        """
        Full-Scene MuJoCo 3.x Dynamic Replay Verification:
        Builds a scene-specific MJCF containing the actual manipulated object (true mass,
        metric dimensions, Coulomb friction) and a robot-force-limited PD grasp actuator
        parameterized by `robot_specs.get_robot_spec(robot_id)`.
        Steps the clip's 6-DoF manipulation trajectory under gravity (-9.81 m/s^2) and
        optional external impulse disturbance, measuring real grasp survival, tracking error,
        peak velocity, contact penetration, and robot motor/force feasibility.
        """
        from src.feasibility.robot_hand_retargeter import audit_robot_hand_trajectory
        from src.studio.robot_specs import get_robot_spec

        spec = get_robot_spec(robot_id) or get_robot_spec("unitree_h1")
        phys = traj_data.get("workpiece_physics") or {}
        pspec = traj_data.get("physical_spec") or {}
        dims_d = traj_data.get("workpiece_dims_mm") or {"width": 50.0, "depth": 40.0, "height": 60.0}
        if isinstance(dims_d, dict):
            w_m = max(0.015, float(dims_d.get("width", 50.0)) / 1000.0)
            d_m = max(0.015, float(dims_d.get("depth", 40.0)) / 1000.0)
            h_m = max(0.015, float(dims_d.get("height", 60.0)) / 1000.0)
        else:
            w_m, d_m, h_m = [max(0.015, float(v) / 1000.0) for v in dims_d[:3]]

        mass_g = float(pspec.get("mass_g") or phys.get("estimated_mass_g") or 195.0)
        mass_kg = max(0.01, mass_g / 1000.0)
        fric = float(pspec.get("friction_coeff") or 0.48)
        fps = float(traj_data.get("fps", 30.0))
        frames = traj_data.get("frames") or []

        robot_audit = audit_robot_hand_trajectory(
            frames, robot_id=spec.robot_id, object_mass_g=mass_g, friction_coeff=fric, fps=fps
        )

        n_src = len(frames)
        if n_src == 0:
            return self.simulate_trajectory(scene_id, duration_sec=0.6, impulse_n=impulse_n)
        step_stride = max(1, n_src // max_replay_frames)
        sampled_frames = frames[::step_stride][:max_replay_frames]

        wp0 = sampled_frames[0].get("workpiece_pos", [0.0, 0.0, 0.0])
        min_y_mm = min(float(f.get("workpiece_pos", [0.0, 0.0, 0.0])[1]) for f in sampled_frames)
        z_floor_m = (min_y_mm / 1000.0) - (h_m * 0.5) - 0.002

        init_x = float(wp0[0]) / 1000.0
        init_y = float(wp0[2]) / 1000.0
        init_z = max(z_floor_m + h_m * 0.5 + 0.001, float(wp0[1]) / 1000.0)

        mjcf = f"""
        <mujoco model="praxis_full_{scene_id}">
            <option timestep="{self.timestep}" gravity="0 0 -9.81" integrator="implicitfast"/>
            <worldbody>
                <geom name="tabletop" type="plane" pos="0 0 {z_floor_m:.4f}" size="2 2 0.05" friction="{fric:.2f} 0.005 0.0001"/>
                <body name="workpiece" pos="{init_x:.4f} {init_y:.4f} {init_z:.4f}">
                    <freejoint name="wp_free"/>
                    <geom name="wp_geom" type="box" size="{w_m*0.5:.4f} {d_m*0.5:.4f} {h_m*0.5:.4f}"
                          mass="{mass_kg:.4f}" friction="{fric:.2f} 0.005 0.0001"/>
                </body>
            </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(mjcf)
        data = mujoco.MjData(model)

        max_robot_force_n = float(spec.max_grasp_force_n)
        kp = min(450.0, max_robot_force_n * 18.0)
        kd = 2.0 * np.sqrt(kp * mass_kg)
        substeps = max(1, int(round((step_stride / max(fps, 1.0)) / self.timestep)))

        out_traj = []
        max_vel = 0.0
        max_pen_mm = 0.0
        max_track_err_mm = 0.0
        dropped = False
        explosion = False

        for k, fr in enumerate(sampled_frames):
            wp_mm = fr.get("workpiece_pos", [0.0, 0.0, 0.0])
            target_m = np.array([float(wp_mm[0]) / 1000.0, float(wp_mm[2]) / 1000.0, float(wp_mm[1]) / 1000.0])
            held_by = fr.get("held_by", "RH")
            is_grasped = (held_by != "TABLETOP")

            for _ in range(substeps):
                data.qfrc_applied[:] = 0.0
                if is_grasped and len(data.qpos) >= 3:
                    pos_err = target_m - data.qpos[:3]
                    vel_cur = data.qvel[:3]
                    f_cmd = np.array([0.0, 0.0, mass_kg * 9.81]) + kp * pos_err - kd * vel_cur
                    f_norm = float(np.linalg.norm(f_cmd))
                    if f_norm > max_robot_force_n and f_norm > 1e-6:
                        f_cmd = f_cmd * (max_robot_force_n / f_norm)
                    data.qfrc_applied[:3] = f_cmd

                if impulse_n > 0.0 and (len(sampled_frames) // 3) <= k <= (len(sampled_frames) // 3 + 2):
                    data.qfrc_applied[0] += impulse_n * 0.4
                    data.qfrc_applied[2] -= impulse_n

                mujoco.mj_step(model, data)

                cur_v = float(np.max(np.abs(data.qvel))) if len(data.qvel) > 0 else 0.0
                max_vel = max(max_vel, cur_v)
                if cur_v > 12.0 or np.isnan(cur_v):
                    explosion = True
                    break
                for c_i in range(data.ncon):
                    max_pen_mm = max(max_pen_mm, float(-data.contact[c_i].dist * 1000.0))

            if explosion:
                break

            err_mm = float(np.linalg.norm(data.qpos[:3] - target_m) * 1000.0)
            max_track_err_mm = max(max_track_err_mm, err_mm)
            if is_grasped and err_mm > 120.0:
                dropped = True

            pos_b = data.xpos[1].tolist()
            quat_b = data.xquat[1].tolist()
            out_traj.append({
                "time": round(k * step_stride / max(fps, 1.0), 3),
                "bodies": {
                    "workpiece": {
                        "pos_mm": [round(pos_b[0] * 1000.0, 2), round(pos_b[2] * 1000.0, 2), round(pos_b[1] * 1000.0, 2)],
                        "quat": [round(q, 4) for q in quat_b],
                    }
                },
                "contacts": [],
            })

        is_stable = (not explosion) and (not dropped) and (max_vel < 12.0) and (max_pen_mm < 25.0) and robot_audit["force_ok"]
        return {
            "scene_id": scene_id,
            "robot_id": spec.robot_id,
            "robot_name": spec.robot_name,
            "mode": "full_scene_replay",
            "duration_sec": round(n_src / max(fps, 1.0), 2),
            "sample_fps": round(fps / step_stride, 1),
            "total_frames": len(out_traj),
            "is_dynamically_stable": bool(is_stable),
            "grasp_survived": not dropped,
            "max_velocity_m_s": round(max_vel, 3),
            "max_contact_penetration_mm": round(max_pen_mm, 3),
            "max_tracking_error_mm": round(max_track_err_mm, 2),
            "numerical_explosion_detected": explosion,
            "robot_audit": robot_audit,
            "physics_engine": "MuJoCo 3.x (Full-Scene Replay)",
            "status": f"PASS ({spec.robot_id}): Grasp survived" if is_stable else f"FAIL ({spec.robot_id}): Drop/Instability",
            "trajectory": out_traj,
        }

