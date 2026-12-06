"""
Stage-1 Face Detector using OpenCV YuNet (cv2.FaceDetectorYN, ONNX).

Why YuNet instead of Haar Cascades or legacy Caffe SSD?
  1. Haar Cascades rely on visible mouth/nose/eye edge features and often fail
     when a person wears a face mask or turns sideways.
  2. YuNet is OpenCV's modern lightweight CNN face detector (~230 KB ONNX)
     trained on WIDER FACE (including occluded, masked, crowd, and side-profile
     faces), and is natively supported across OpenCV 4.8+ and OpenCV 5.0+.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.config import (
    DEFAULT_DETECTION_CONFIDENCE,
    FACE_DETECTOR_DIR,
    MIN_FACE_PIXELS,
    YUNET_MODEL_FILENAME,
    YUNET_MODEL_URL,
)


@dataclass(frozen=True)
class FaceDetection:
    """Represents one detected face bounding box in pixel coordinates."""

    xmin: int
    ymin: int
    xmax: int
    ymax: int
    confidence: float

    @property
    def width(self) -> int:
        return self.xmax - self.xmin

    @property
    def height(self) -> int:
        return self.ymax - self.ymin


def ensure_detector_weights(
    detector_dir: Path = FACE_DETECTOR_DIR,
    auto_download: bool = True,
) -> Path:
    """
    Verify the YuNet ONNX model exists locally, downloading it from the
    official OpenCV Zoo repository if missing.
    """
    detector_dir.mkdir(parents=True, exist_ok=True)
    model_path = detector_dir / YUNET_MODEL_FILENAME

    if model_path.is_file() and model_path.stat().st_size > 10_000:
        return model_path

    if not auto_download:
        raise FileNotFoundError(
            f"Missing or invalid YuNet face detector weights: {model_path}. "
            "Set auto_download=True or download it manually."
        )

    tmp_path = model_path.with_suffix(".onnx.tmp")
    req = urllib.request.Request(
        YUNET_MODEL_URL,
        headers={"User-Agent": "FaceMaskDetectionProject/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    if len(data) < 10_000 or data.startswith(b"version https://git-lfs"):
        raise RuntimeError("Downloaded file is not a valid YuNet ONNX binary.")
    tmp_path.write_bytes(data)
    tmp_path.replace(model_path)
    return model_path


def apply_nms(
    boxes_xyxy: List[Tuple[int, int, int, int]],
    scores: List[float],
    score_threshold: float,
    nms_threshold: float = 0.30,
) -> List[int]:
    """
    Apply Non-Maximum Suppression to remove duplicate overlapping boxes on
    the same face. Handles OpenCV 4.x and 5.x return shapes uniformly.
    """
    if not boxes_xyxy:
        return []

    boxes_xywh = [[x1, y1, x2 - x1, y2 - y1] for (x1, y1, x2, y2) in boxes_xyxy]
    indices = cv2.dnn.NMSBoxes(
        bboxes=boxes_xywh,
        scores=scores,
        score_threshold=score_threshold,
        nms_threshold=nms_threshold,
    )
    if len(indices) == 0:
        return []
    return [int(i) for i in np.asarray(indices).flatten()]


class FaceDetector:
    """OpenCV YuNet CNN face detector wrapper."""

    def __init__(
        self,
        detector_dir: Path = FACE_DETECTOR_DIR,
        auto_download: bool = True,
        backend_detector: Optional[object] = None,
    ) -> None:
        if backend_detector is not None:
            self._detector = backend_detector
            self.model_path = detector_dir / YUNET_MODEL_FILENAME
            return

        self.model_path = ensure_detector_weights(
            detector_dir=detector_dir,
            auto_download=auto_download,
        )
        self._detector = cv2.FaceDetectorYN.create(
            model=str(self.model_path),
            config="",
            input_size=(320, 320),
            score_threshold=DEFAULT_DETECTION_CONFIDENCE,
            nms_threshold=0.30,
            top_k=5000,
        )

    def detect_faces(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float = DEFAULT_DETECTION_CONFIDENCE,
        nms_threshold: float = 0.30,
    ) -> List[FaceDetection]:
        """
        Detect all faces in a BGR image above conf_threshold.

        Args:
            image_bgr: Non-empty 3-channel BGR image array.
            conf_threshold: Minimum detector confidence in [0.0, 1.0].
            nms_threshold: IoU threshold for Non-Maximum Suppression.

        Returns:
            List of FaceDetection objects sorted left-to-right (xmin ascending).
        """
        if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
            raise ValueError("Input image_bgr must be a non-empty NumPy array.")
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("Input image_bgr must have shape (H, W, 3).")

        img_h, img_w = image_bgr.shape[:2]
        self._detector.setInputSize((img_w, img_h))
        self._detector.setScoreThreshold(float(conf_threshold))
        self._detector.setNMSThreshold(float(nms_threshold))

        _, raw_faces = self._detector.detect(image_bgr)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        candidate_boxes: List[Tuple[int, int, int, int]] = []
        candidate_scores: List[float] = []

        # YuNet row: [x, y, w, h, ...10 landmark coords..., score]
        for row in raw_faces:
            score = float(row[14])
            if score < conf_threshold:
                continue

            x, y, w, h = [float(v) for v in row[:4]]
            xmin = max(0, min(int(round(x)), img_w - 1))
            ymin = max(0, min(int(round(y)), img_h - 1))
            xmax = max(0, min(int(round(x + w)), img_w))
            ymax = max(0, min(int(round(y + h)), img_h))

            if (xmax - xmin) < MIN_FACE_PIXELS or (ymax - ymin) < MIN_FACE_PIXELS:
                continue

            candidate_boxes.append((xmin, ymin, xmax, ymax))
            candidate_scores.append(score)

        keep_indices = apply_nms(
            candidate_boxes,
            candidate_scores,
            score_threshold=conf_threshold,
            nms_threshold=nms_threshold,
        )

        results = [
            FaceDetection(
                xmin=candidate_boxes[idx][0],
                ymin=candidate_boxes[idx][1],
                xmax=candidate_boxes[idx][2],
                ymax=candidate_boxes[idx][3],
                confidence=round(candidate_scores[idx], 4),
            )
            for idx in keep_indices
        ]
        # Deterministic left-to-right ordering for consistent #1, #2, ... face numbering
        results.sort(key=lambda d: (d.xmin, d.ymin))
        return results
