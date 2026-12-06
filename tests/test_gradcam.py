"""
Unit tests for Phase 4: Grad-CAM Helpers, Hard-Case Simulators & Model Ranking.
"""

import numpy as np
import pytest

from src.models.evaluation import (
    classify_face_box_difficulty,
    measure_brightness_v,
    recommend_deployment_model,
    simulate_low_light,
    simulate_lower_face_occlusion,
)
from src.models.gradcam import normalize_heatmap, overlay_gradcam_on_bgr


def test_normalize_heatmap_handles_zeros_and_positive_values() -> None:
    zeros = np.zeros((7, 7), dtype=np.float32)
    assert np.all(normalize_heatmap(zeros) == 0.0)

    raw = np.array([[-2.0, 0.0], [1.0, 4.0]], dtype=np.float32)
    norm = normalize_heatmap(raw)
    assert norm[0, 0] == pytest.approx(0.0)
    assert norm[1, 1] == pytest.approx(1.0)
    assert norm[1, 0] == pytest.approx(0.25)


def test_overlay_gradcam_preserves_shape_and_dtype() -> None:
    face = np.full((120, 100, 3), 128, dtype=np.uint8)
    heatmap = np.linspace(0.0, 1.0, 49, dtype=np.float32).reshape(7, 7)

    blended = overlay_gradcam_on_bgr(face, heatmap, alpha=0.4)
    assert blended.shape == face.shape
    assert blended.dtype == np.uint8
    assert not np.array_equal(blended, face)


def test_hard_case_simulators_and_difficulty_tags() -> None:
    bright_face = np.full((100, 100, 3), 200, dtype=np.uint8)
    dark_face = simulate_low_light(bright_face)
    assert measure_brightness_v(dark_face) < measure_brightness_v(bright_face)

    occluded = simulate_lower_face_occlusion(bright_face)
    assert occluded.shape == bright_face.shape
    assert not np.array_equal(occluded, bright_face)

    tags = classify_face_box_difficulty(
        dark_face, num_faces_in_image=5, box_width=24, box_height=40
    )
    assert set(tags) == {"low_light", "multi_person", "side_or_narrow", "small_face"}


def test_recommend_deployment_model_ranks_macro_f1_then_latency() -> None:
    sample_summary = {
        "models": {
            "custom_cnn": {"macro_f1": 0.78, "accuracy": 0.85, "latency_ms_per_face": 8.0},
            "mobilenet_v2": {"macro_f1": 0.91, "accuracy": 0.94, "latency_ms_per_face": 18.0},
            "efficientnet_b0": {"macro_f1": 0.91, "accuracy": 0.94, "latency_ms_per_face": 32.0},
        }
    }
    assert recommend_deployment_model(sample_summary) == "mobilenet_v2"
