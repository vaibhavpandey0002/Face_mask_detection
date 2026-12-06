"""
Unit tests for Phase 2: Stage-1 OpenCV YuNet Face Detector.
"""

from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pytest

from src.config import FACE_DETECTOR_DIR, YUNET_MODEL_FILENAME
from src.models.detector import (
    FaceDetection,
    FaceDetector,
    apply_nms,
    ensure_detector_weights,
)


class _MockYuNet:
    """Minimal mock of cv2.FaceDetectorYN returning synthetic YuNet rows."""

    def __init__(self, faces: Optional[np.ndarray]) -> None:
        self._faces = faces
        self.input_size: Tuple[int, int] = (0, 0)
        self.score_threshold: float = 0.5
        self.nms_threshold: float = 0.3

    def setInputSize(self, size: Tuple[int, int]) -> None:
        self.input_size = size

    def setScoreThreshold(self, val: float) -> None:
        self.score_threshold = val

    def setNMSThreshold(self, val: float) -> None:
        self.nms_threshold = val

    def detect(self, image: np.ndarray) -> Tuple[int, Optional[np.ndarray]]:
        assert self.input_size == (image.shape[1], image.shape[0])
        return (1, self._faces)


def test_invalid_images_raise_value_error() -> None:
    detector = FaceDetector(backend_detector=_MockYuNet(None))

    with pytest.raises(ValueError):
        detector.detect_faces(np.array([], dtype=np.uint8))

    with pytest.raises(ValueError):
        detector.detect_faces(np.zeros((100, 100), dtype=np.uint8))


def test_nms_suppresses_overlapping_and_keeps_distinct_faces() -> None:
    boxes = [
        (50, 50, 150, 150),    # Face A (high score)
        (54, 52, 152, 152),    # Duplicate overlap on Face A (lower score)
        (220, 60, 310, 160),   # Face B (distinct person)
    ]
    scores = [0.95, 0.72, 0.88]

    kept = apply_nms(boxes, scores, score_threshold=0.5, nms_threshold=0.4)
    assert kept == [0, 2]


def test_detector_filters_clamps_and_sorts_faces() -> None:
    # YuNet row: [x, y, w, h, 10 landmark coords (0s), score]
    def _row(x: float, y: float, w: float, h: float, score: float) -> list[float]:
        return [x, y, w, h] + [0.0] * 10 + [score]

    mock_rows = np.array(
        [
            _row(240, 40, 100, 100, 0.91),   # Right face
            _row(40, 20, 80, 60, 0.30),      # Below threshold -> filtered
            _row(-15, 20, 100, 100, 0.87),   # Left face (xmin clamped to 0)
        ],
        dtype=np.float32,
    )
    detector = FaceDetector(backend_detector=_MockYuNet(mock_rows))
    image = np.zeros((200, 400, 3), dtype=np.uint8)

    detections = detector.detect_faces(image, conf_threshold=0.5)
    assert len(detections) == 2
    assert isinstance(detections[0], FaceDetection)
    # Left face comes first, clamped at xmin=0
    assert detections[0].xmin == 0
    assert detections[0].xmax == 85
    assert detections[0].confidence == pytest.approx(0.87, abs=1e-4)
    # Right face comes second
    assert detections[1].xmin == 240
    assert detections[1].confidence == pytest.approx(0.91, abs=1e-4)


def test_missing_weights_raises_when_auto_download_disabled(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ensure_detector_weights(detector_dir=tmp_path, auto_download=False)


def test_real_yunet_weights_load_and_handle_empty_scene() -> None:
    if not (FACE_DETECTOR_DIR / YUNET_MODEL_FILENAME).is_file():
        pytest.skip("YuNet ONNX weights not downloaded")

    detector = FaceDetector(detector_dir=FACE_DETECTOR_DIR, auto_download=False)
    blank = np.zeros((300, 300, 3), dtype=np.uint8)
    detections = detector.detect_faces(blank, conf_threshold=0.5)
    assert detections == []
