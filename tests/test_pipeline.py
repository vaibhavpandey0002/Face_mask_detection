"""
Unit & Integration Tests for Phase 5: Classifier, RAM-Only Pipeline & Reporting.
"""

import json
from typing import Optional, Tuple

import cv2
import numpy as np
import pytest

from src.models.classifier import MaskClassifier, preprocess_face_crop
from src.models.detector import FaceDetector
from src.utils.pipeline import MaskDetectionPipeline, decode_image_bytes
from src.utils.reporting import (
    build_summary_dict,
    export_report_csv,
    export_report_json,
    export_report_markdown,
)


class _MockYuNetFaces:
    def __init__(self, rows: Optional[np.ndarray]) -> None:
        self._rows = rows

    def setInputSize(self, size: Tuple[int, int]) -> None:
        pass

    def setScoreThreshold(self, val: float) -> None:
        pass

    def setNMSThreshold(self, val: float) -> None:
        pass

    def detect(self, image: np.ndarray):
        return (1, self._rows)


class _MockKerasModel:
    """Returns fixed softmax probabilities in order CLASS_NAMES = [incorrect, with_mask, without_mask]."""

    def __init__(self, probs: np.ndarray) -> None:
        self._probs = probs

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        assert batch.ndim == 4
        assert batch.shape[1:] == (224, 224, 3)
        assert batch.dtype == np.float32
        return self._probs[: len(batch)]


def test_preprocess_and_classifier_threshold_uncertain() -> None:
    crop = np.full((80, 60, 3), 150, dtype=np.uint8)
    rgb = preprocess_face_crop(crop)
    assert rgb.shape == (224, 224, 3)
    assert rgb.dtype == np.float32

    # Probs: [incorrect, with_mask, without_mask]
    probs = np.array(
        [
            [0.05, 0.90, 0.05],   # Confident MASK
            [0.45, 0.35, 0.20],   # Below 0.60 threshold -> UNCERTAIN
        ],
        dtype=np.float32,
    )
    classifier = MaskClassifier(model=_MockKerasModel(probs), model_name="MockNet")
    preds = classifier.predict_batch([crop, crop], conf_threshold=0.60)

    assert preds[0].class_key == "with_mask"
    assert preds[0].display_label == "MASK"
    assert preds[0].is_uncertain is False

    assert preds[1].class_key == "uncertain"
    assert preds[1].display_label == "UNCERTAIN"
    assert preds[1].is_uncertain is True


def test_corrupt_image_bytes_raises_value_error() -> None:
    with pytest.raises(ValueError):
        decode_image_bytes(b"")
    with pytest.raises(ValueError):
        decode_image_bytes(b"not-a-valid-image-payload")


def test_pipeline_no_face_found_and_multi_face_counts() -> None:
    img = np.full((240, 320, 3), 180, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", img)
    assert ok
    img_bytes = encoded.tobytes()

    # 1. No-face-found case
    empty_pipeline = MaskDetectionPipeline(
        detector=FaceDetector(backend_detector=_MockYuNetFaces(None)),
        classifier=MaskClassifier(model=_MockKerasModel(np.zeros((1, 3), dtype=np.float32))),
    )
    res_empty = empty_pipeline.process_image_bytes(img_bytes)
    assert res_empty.no_face_found is True
    assert res_empty.total_faces == 0
    assert sum(res_empty.counts.values()) == 0

    # 2. Multi-face case: 3 faces (MASK, NO MASK, INCORRECT MASK)
    def _row(x: float, y: float, w: float, h: float, score: float) -> list[float]:
        return [x, y, w, h] + [0.0] * 10 + [score]

    rows = np.array(
        [
            _row(20, 30, 60, 70, 0.95),
            _row(120, 30, 60, 70, 0.92),
            _row(220, 30, 60, 70, 0.89),
        ],
        dtype=np.float32,
    )
    probs = np.array(
        [
            [0.02, 0.95, 0.03],  # with_mask
            [0.03, 0.04, 0.93],  # without_mask
            [0.85, 0.10, 0.05],  # mask_weared_incorrect
        ],
        dtype=np.float32,
    )
    multi_pipeline = MaskDetectionPipeline(
        detector=FaceDetector(backend_detector=_MockYuNetFaces(rows)),
        classifier=MaskClassifier(model=_MockKerasModel(probs), model_name="MobileNetV2"),
    )
    res = multi_pipeline.process_image_bytes(img_bytes, det_threshold=0.5, cls_threshold=0.6)

    assert res.no_face_found is False
    assert res.total_faces == 3
    assert res.counts["with_mask"] == 1
    assert res.counts["without_mask"] == 1
    assert res.counts["mask_weared_incorrect"] == 1
    assert res.annotated_bgr.shape == img.shape
    # Verify annotations actually drew onto the canvas
    assert not np.array_equal(res.annotated_bgr, img)

    # 3. Verify anonymous report generation (JSON, CSV, Markdown)
    summary = build_summary_dict(
        input_mode="Image Upload",
        model_name="MobileNetV2",
        confidence_threshold=0.6,
        counts=res.counts,
        faces=res.faces,
        inference_ms=res.inference_ms,
    )
    parsed_json = json.loads(export_report_json(summary))
    assert parsed_json["total_faces_counted"] == 3
    assert parsed_json["anonymous_counts"]["MASK"] == 1
    assert parsed_json["anonymous_counts"]["NO MASK"] == 1
    assert parsed_json["anonymous_counts"]["INCORRECT MASK"] == 1

    csv_text = export_report_csv(summary)
    assert "INCORRECT MASK" in csv_text
    assert "#1" not in csv_text  # Face # column stores integer 1, 2, 3

    md_text = export_report_markdown(summary)
    assert "Anonymous Summary Report" in md_text
    assert "33.33%" in md_text
