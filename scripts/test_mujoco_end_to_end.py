"""
End-to-End MuJoCo Digital Twin & Superposition Verification.
Runs on Master Lock No. 3 video demonstration (frames 0, 75, 150, 249).
Generates:
1. Pure MuJoCo 3D Digital Twin renders.
2. 1:1 Superposition overlay directly on the real video.
3. 3-panel comparative strips (Real Video | MuJoCo 3D Twin | 1:1 Superposition).
"""

import os
import sys
import cv2
import numpy as np

REPO_ROOT = r"C:\Silvere\Encours\Developpement\Praxis"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.pose_extraction.mujoco_engine.digital_twin_solver import MuJoCoDigitalTwinSolver

def run_mujoco_verification():
    solver = MuJoCoDigitalTwinSolver()
    video_path = os.path.join(REPO_ROOT, "data/clips/LPL_MasterLock_No3_clip_40s_50s.mp4")
    artifact_dir = r"C:\Users\silve\.gemini\antigravity\brain\5eb7cf8d-a6d8-47a0-ad1d-925676cd6bf3"

    cap = cv2.VideoCapture(video_path)
    test_frames = [
        (0, "Frame 0: Approche Initiale", False),
        (75, "Frame 75: Maintien & Alignement Cles", False),
        (150, "Frame 150: Insertion de l'Outil", False),
        (249, "Frame 249: Pointage Logo & Declenchement", True),
    ]

    triplets = []

    for fidx, title, is_pointing in test_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        # Resize video frame to 640x360 for clean rendering
        frame_640 = cv2.resize(frame, (640, 360))

        # Solve 3D state in MuJoCo
        solver.solve_masterlock_frame(fidx, total_frames=300, is_pointing=is_pointing)

        # Render 3D twin and 1:1 superposition
        sim_3d, overlay, iou = solver.render_superposition_frame(frame_640, alpha_flesh=0.48)

        print(f"[+] Frame {fidx:3d} ({title}): IoU Flesh Coverage = {iou*100:.1f}%")

        # Add banners
        def banner(img, txt, col):
            v = img.copy()
            cv2.rectangle(v, (6, 6), (420, 28), (15, 20, 25), -1)
            cv2.putText(v, txt, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            return v

        v_raw = banner(frame_640, f"Video Reelle | {title}", (255, 255, 255))
        v_sim = banner(sim_3d, f"Jumeau 3D MuJoCo (Capsules & Solides)", (52, 211, 153))
        v_over = banner(overlay, f"Superposition 1:1 | Couverture: {iou*100:.1f}%", (0, 220, 255))

        # Horizontal strip for this frame: [Real | 3D Twin | Superposition]
        strip = np.hstack([v_raw, v_sim, v_over])
        triplets.append(strip)

    cap.release()

    if triplets:
        board = np.vstack(triplets)
        out_path = os.path.join(artifact_dir, "mujoco_digital_twin_superposition_board.jpg")
        cv2.imwrite(out_path, board)
        print(f"\n[+] Full MuJoCo Digital Twin Board saved to: {out_path}")

if __name__ == "__main__":
    run_mujoco_verification()
