"""
Florence-2 Zero-Shot Multi-Object Detector (`src/dynamics/florence2_detector.py`).

Uses Microsoft's open-source `microsoft/Florence-2-base` (0.23B params, 100% free,
no API key, ~0.15s/frame on Colab T4 GPU) with the `<OD>` (Object Detection) task to
discover ALL rigid objects across periodic video keyframes — including objects that
enter mid-clip or late-clip (unboxing, tool changes, multi-object scenes like WD-40).

Detected non-hand object crops are then passed to `VisualObjectIdentifier` (Gemini Vision
or catalog/Wikipedia grounding) to resolve exact brand/model, function, weight (g),
3D dimensions (mm), and minimum robot grip force (N).
"""

import os
from typing import Dict, List, Optional

import cv2
import numpy as np

# Labels to exclude because they represent the human operator rather than manipulated objects
_HUMAN_BODY_LABELS = {
    "person", "human", "man", "woman", "hand", "human hand", "finger",
    "arm", "human arm", "wrist", "forearm", "face", "head", "body",
    "table", "desk", "floor", "wall", "background", "wood", "surface",
}

_FLORENCE_MODEL = None
_FLORENCE_PROCESSOR = None
_FLORENCE_FAILED = False


class Florence2ObjectDetector:
    """
    Periodic multi-object detector powered by `microsoft/Florence-2-base` on CUDA GPU.
    Gracefully returns `[]` if GPU or model weights are unavailable (CPU offline fallback).
    """

    def __init__(self, model_id: str = "microsoft/Florence-2-base", device: str = "cuda"):
        self.model_id = model_id
        self.device = device

    def _ensure_loaded(self) -> bool:
        global _FLORENCE_MODEL, _FLORENCE_PROCESSOR, _FLORENCE_FAILED
        if _FLORENCE_FAILED:
            return False
        if _FLORENCE_MODEL is not None and _FLORENCE_PROCESSOR is not None:
            return True
        try:
            import torch
            if self.device == "cuda" and not torch.cuda.is_available():
                return False
            from transformers import AutoModelForCausalLM, AutoProcessor

            dtype = torch.float16 if (self.device == "cuda" and torch.cuda.is_available()) else torch.float32
            print(f"  [FLORENCE-2] Loading {self.model_id} on {self.device}...", flush=True)
            _FLORENCE_PROCESSOR = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
            _FLORENCE_MODEL = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                trust_remote_code=True,
            ).to(self.device)
            _FLORENCE_MODEL.eval()
            print("  [OK] Florence-2 loaded for zero-shot multi-object detection!", flush=True)
            return True
        except Exception as e:
            print(f"  [!] Florence-2 unavailable ({e}), falling back to hand-contact snapshots.", flush=True)
            _FLORENCE_FAILED = True
            return False

    def detect_frame(self, bgr_frame: np.ndarray) -> List[Dict]:
        """
        Runs Florence-2 `<OD>` on a single BGR frame and returns non-human object detections:
        `[{"label": str, "bbox": [x0, y0, x1, y1], "crop_jpeg": bytes}, ...]`.
        """
        if not self._ensure_loaded():
            return []
        try:
            import torch
            from PIL import Image

            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            h, w = bgr_frame.shape[:2]

            task_prompt = "<OD>"
            inputs = _FLORENCE_PROCESSOR(text=task_prompt, images=pil_img, return_tensors="pt")
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            inputs = {
                k: (v.to(self.device, dtype=dtype) if v.dtype.is_floating_point else v.to(self.device))
                for k, v in inputs.items()
            }

            with torch.no_grad():
                generated_ids = _FLORENCE_MODEL.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=512,
                    num_beams=3,
                )
            generated_text = _FLORENCE_PROCESSOR.batch_decode(generated_ids, skip_special_tokens=False)[0]
            parsed = _FLORENCE_PROCESSOR.post_process_generation(
                generated_text, task=task_prompt, image_size=(w, h)
            )
            od = parsed.get("<OD>") or {}
            bboxes = od.get("bboxes") or []
            labels = od.get("labels") or []

            out: List[Dict] = []
            for box, lbl in zip(bboxes, labels):
                clean_lbl = str(lbl).strip().lower()
                if not clean_lbl or clean_lbl in _HUMAN_BODY_LABELS:
                    continue
                x0, y0, x1, y1 = [int(round(v)) for v in box]
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(w, x1), min(h, y1)
                bw, bh = x1 - x0, y1 - y0
                if bw < 20 or bh < 20 or (bw * bh) > 0.85 * (w * h):
                    continue
                crop = bgr_frame[y0:y1, x0:x1]
                ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                if not ok:
                    continue
                out.append({
                    "label": str(lbl).strip(),
                    "bbox": [x0, y0, x1, y1],
                    "area": bw * bh,
                    "crop_jpeg": buf.tobytes(),
                })
            return out
        except Exception as e:
            print(f"  [!] Florence-2 frame inference skipped ({e})", flush=True)
            return []

    def scan_video_objects(
        self,
        video_path: str,
        interval_sec: float = 2.5,
        max_frames: int = 12,
    ) -> List[Dict]:
        """
        Periodically scans `video_path` with Florence-2 `<OD>`, grouping repeated detections
        by normalized label to track each object's `[frame_appear, frame_disappear]` lifecycle
        and keeping its cleanest cropped JPEG for downstream Gemini Vision physical grounding.
        """
        if not os.path.isfile(video_path) or not self._ensure_loaded():
            return []

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        step = max(1, int(round(fps * interval_sec)))
        if total_frames // step > max_frames:
            step = max(1, total_frames // max_frames)

        grouped: Dict[str, Dict] = {}
        for idx in range(0, total_frames, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            dets = self.detect_frame(frame)
            for d in dets:
                key = d["label"].lower()
                if key not in grouped:
                    grouped[key] = {
                        "label": d["label"],
                        "frame_appear": idx,
                        "frame_disappear": idx,
                        "t_appear_sec": round(idx / fps, 2),
                        "t_disappear_sec": round(idx / fps, 2),
                        "best_area": d["area"],
                        "best_frame_idx": idx,
                        "best_bbox": d["bbox"],
                        "crop_jpeg": d["crop_jpeg"],
                        "detections_count": 1,
                    }
                else:
                    g = grouped[key]
                    g["frame_disappear"] = max(g["frame_disappear"], idx)
                    g["t_disappear_sec"] = round(g["frame_disappear"] / fps, 2)
                    g["detections_count"] += 1
                    if d["area"] > g["best_area"]:
                        g["best_area"] = d["area"]
                        g["best_frame_idx"] = idx
                        g["best_bbox"] = d["bbox"]
                        g["crop_jpeg"] = d["crop_jpeg"]
        cap.release()
        return sorted(grouped.values(), key=lambda x: (-x["detections_count"], -x["best_area"]))
