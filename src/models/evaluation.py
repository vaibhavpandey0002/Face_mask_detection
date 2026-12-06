"""
Hard-Case Stress Testing & Model Comparison Helpers.

Supports:
  1. Generating realistic hard-case perturbations (low light, hand/scarf
     occlusion simulation) to measure robustness without inventing metrics.
  2. Tagging real test images by difficulty (multi-person crowds, low light,
     narrow/side-angle face boxes).
  3. Loading real Colab `evaluation_summary.json` results for ranking and
     justifying the production model choice.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np


def simulate_low_light(image_bgr: np.ndarray, gamma: float = 2.6, gain: float = 0.45) -> np.ndarray:
    """
    Darken an image nonlinearly (gamma > 1 + exposure gain < 1) to simulate
    dim indoor/nighttime camera conditions for stress testing.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("image_bgr must be non-empty.")
    norm = image_bgr.astype(np.float32) / 255.0
    darkened = np.power(norm, gamma) * gain
    return np.clip(darkened * 255.0, 0, 255).astype(np.uint8)


def simulate_lower_face_occlusion(
    image_bgr: np.ndarray,
    occluder_color_bgr: tuple[int, int, int] = (140, 165, 200),
) -> np.ndarray:
    """
    Cover the lower-half mouth/chin region with a smooth skin/fabric-toned
    patch to test whether the classifier confuses hands/scarves with masks.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("image_bgr must be non-empty.")
    out = image_bgr.copy()
    h, w = out.shape[:2]
    x1, x2 = int(w * 0.22), int(w * 0.78)
    y1, y2 = int(h * 0.52), int(h * 0.92)
    cv2.rectangle(out, (x1, y1), (x2, y2), occluder_color_bgr, thickness=-1)
    # Soften patch edges slightly
    out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (9, 9), 0)
    return out


def measure_brightness_v(image_bgr: np.ndarray) -> float:
    """Return mean HSV Value (0-255) to identify naturally low-light images."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 2]))


def classify_face_box_difficulty(
    image_bgr: np.ndarray,
    num_faces_in_image: int,
    box_width: int,
    box_height: int,
) -> List[str]:
    """Tag a test face with applicable real-world difficulty flags."""
    tags: List[str] = []
    if measure_brightness_v(image_bgr) < 80.0:
        tags.append("low_light")
    if num_faces_in_image >= 4:
        tags.append("multi_person")
    aspect = box_width / max(box_height, 1)
    if aspect < 0.72:
        tags.append("side_or_narrow")
    if min(box_width, box_height) < 40:
        tags.append("small_face")
    return tags


def load_evaluation_summary(summary_path: Path) -> Optional[Dict[str, Any]]:
    """Load real Colab evaluation_summary.json if available; return None otherwise."""
    if not summary_path.is_file():
        return None
    with open(summary_path, "r", encoding="utf-8") as f:
        return json.load(f)


def recommend_deployment_model(summary: Dict[str, Any]) -> Optional[str]:
    """
    Recommend the best deployment model from real evaluation metrics using a
    transparent composite score balancing Macro-F1 (class-imbalance fairness)
    and CPU latency efficiency.
    """
    models = summary.get("models", {})
    if not models:
        return None

    def _score(entry: Dict[str, Any]) -> tuple[float, float, float]:
        macro_f1 = float(entry.get("macro_f1", 0.0))
        acc = float(entry.get("accuracy", 0.0))
        latency = float(entry.get("latency_ms_per_face", 9999.0))
        # Prioritize Macro-F1 first, then Accuracy, then lower latency
        return (round(macro_f1, 4), round(acc, 4), -latency)

    return max(models.keys(), key=lambda k: _score(models[k]))
