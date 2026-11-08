import json
import numpy as np

files = [
    "data/processed/09_abus_shot2_spp_picking_trajectory.json",
    "data/processed/09_abus_shot1_key_check_trajectory.json",
    "data/processed/09_abus_shot3_shackle_pop_trajectory.json",
    "data/processed/07_lpl_masterlock_trajectory.json",
    "data/processed/07_masterlock_shot3_shackle_bypass_trajectory.json",
    "data/processed/01_lpl_dropkey_trajectory.json",
    "data/processed/01_dropkey_shot2_cylinder_insert_trajectory.json",
]

print(f"| Demonstration Shot | Workpiece Dims (mm) | Mass (g) | Density (g/cm\u00b3) | Grip (N) | LH-RH Span Mean (mm) | Span Min-Max (mm) |")
print("|:---|:---:|:---:|:---:|:---:|:---:|:---:|")

for fpath in files:
    with open(fpath, "r", encoding="utf-8") as f:
        d = json.load(f)
    cid = d.get("clip_id")
    dims = d.get("workpiece_dims_mm", {})
    dims_str = f"{dims.get('width')}x{dims.get('thickness')}x{dims.get('height')}"
    phys = d.get("workpiece_physics", {})
    mass = phys.get("estimated_mass_g")
    density = phys.get("density_g_cm3")
    grip = phys.get("min_grip_force_n")
    
    spans = []
    for fr in d.get("frames", []):
        if fr.get("lh_joints") and fr.get("rh_joints"):
            p_lh = np.array(fr["lh_joints"][0])
            p_rh = np.array(fr["rh_joints"][0])
            spans.append(float(np.linalg.norm(p_rh - p_lh)))
    
    if spans:
        span_mean = round(float(np.mean(spans)), 1)
        span_range = f"{round(min(spans), 1)} - {round(max(spans), 1)}"
    else:
        span_mean = "N/A"
        span_range = "N/A"
        
    print(f"| **`{cid}`** | {dims_str} | **{mass}g** | {density} | **{grip}N** | **{span_mean} mm** | {span_range} mm |")
