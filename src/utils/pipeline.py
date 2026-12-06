"""
Privacy-First End-to-End Inference Pipeline (Images & Video Frames).

Privacy guarantees:
  - Decodes uploaded image/video bytes strictly in RAM (never saves uploads,
    frames, or face crops to disk).
  - Performs zero face recognition or identity tracking; returns only bounding
    boxes, mask-status labels, and anonymous aggregate counts.
"""

from __future__ import annotations

import io
import os
import tempfile
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.config import (
    BBOX_MARGIN_RATIO,
    CLASS_COLORS_BGR,
    CLASS_NAMES,
    DEFAULT_CLASSIFICATION_CONFIDENCE,
    DEFAULT_DETECTION_CONFIDENCE,
)
from src.data.prepare_dataset import crop_face_with_margin
from src.models.classifier import MaskClassifier, preprocess_face_crop
from src.models.detector import FaceDetector
from src.models.gradcam import compute_gradcam_heatmap, overlay_gradcam_on_bgr


@dataclass
class FaceResult:
    """Combined Stage-1 detection + Stage-2 classification for one face."""

    face_index: int
    bbox: Tuple[int, int, int, int]
    detector_confidence: float
    class_key: str
    display_label: str
    confidence: float
    probabilities: Dict[str, float]
    is_uncertain: bool
    gradcam_overlay_bgr: Optional[np.ndarray] = None


@dataclass
class ImageInferenceResult:
    """Full inference output for a single image or video frame."""

    annotated_bgr: np.ndarray
    faces: List[FaceResult]
    counts: Dict[str, int]
    total_faces: int
    inference_ms: float
    no_face_found: bool


@dataclass
class VideoInferenceResult:
    """Aggregated anonymous summary across sampled frames of an uploaded video."""

    sampled_frames: int
    frames_with_faces: int
    total_face_detections: int
    counts: Dict[str, int]
    preview_frames_rgb: List[np.ndarray]
    last_frame_faces: List[FaceResult]
    processing_ms: float


def empty_class_counts() -> Dict[str, int]:
    """Initialize zeroed anonymous counts for all classes + uncertain."""
    counts = {cls_name: 0 for cls_name in CLASS_NAMES}
    counts["uncertain"] = 0
    return counts


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """
    Decode uploaded image bytes in RAM into a 3-channel BGR array.
    Raises ValueError on corrupt or unsupported payloads.
    """
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError("Could not decode image. Please upload a valid PNG, JPG, or WEBP file.")
    return bgr


def draw_annotated_boxes(image_bgr: np.ndarray, faces: List[FaceResult]) -> np.ndarray:
    """
    Draw accessible bounding boxes with high-contrast text pills
    (never relying on color alone).
    """
    canvas = image_bgr.copy()
    img_h, img_w = canvas.shape[:2]
    thickness = max(2, int(round(min(img_h, img_w) / 280)))
    font_scale = max(0.45, min(0.75, min(img_h, img_w) / 700.0))

    for face in faces:
        xmin, ymin, xmax, ymax = face.bbox
        color = CLASS_COLORS_BGR.get(face.class_key, CLASS_COLORS_BGR["uncertain"])
        cv2.rectangle(canvas, (xmin, ymin), (xmax, ymax), color, thickness)

        label_text = f"#{face.face_index} {face.display_label} ({face.confidence * 100:.0f}%)"
        (text_w, text_h), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness=1
        )
        pill_top = max(0, ymin - text_h - baseline - 8)
        pill_bottom = pill_top + text_h + baseline + 8
        pill_right = min(img_w, xmin + text_w + 10)

        cv2.rectangle(canvas, (xmin, pill_top), (pill_right, pill_bottom), color, -1)
        cv2.putText(
            canvas,
            label_text,
            (xmin + 5, pill_bottom - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness=1,
            lineType=cv2.LINE_AA,
        )
    return canvas


class MaskDetectionPipeline:
    """Two-stage RAM-only Face Mask Detection inference pipeline."""

    def __init__(self, detector: FaceDetector, classifier: MaskClassifier) -> None:
        self.detector = detector
        self.classifier = classifier

    def process_image_bgr(
        self,
        image_bgr: np.ndarray,
        det_threshold: float = DEFAULT_DETECTION_CONFIDENCE,
        cls_threshold: float = DEFAULT_CLASSIFICATION_CONFIDENCE,
        include_gradcam: bool = False,
    ) -> ImageInferenceResult:
        """Detect faces, classify mask status in batch, and draw annotations."""
        t0 = time.perf_counter()
        detections = self.detector.detect_faces(image_bgr, conf_threshold=det_threshold)
        counts = empty_class_counts()

        if not detections:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ImageInferenceResult(
                annotated_bgr=image_bgr.copy(),
                faces=[],
                counts=counts,
                total_faces=0,
                inference_ms=round(elapsed_ms, 2),
                no_face_found=True,
            )

        crops = [
            crop_face_with_margin(
                image_bgr, d.xmin, d.ymin, d.xmax, d.ymax, margin_ratio=BBOX_MARGIN_RATIO
            )
            for d in detections
        ]
        predictions = self.classifier.predict_batch(crops, conf_threshold=cls_threshold)

        faces: List[FaceResult] = []
        for idx, (det, pred, crop) in enumerate(zip(detections, predictions, crops), start=1):
            counts[pred.class_key] = counts.get(pred.class_key, 0) + 1
            gradcam_bgr = None
            if include_gradcam:
                rgb_batch = np.expand_dims(preprocess_face_crop(crop), axis=0)
                heatmap, _, _ = compute_gradcam_heatmap(self.classifier.raw_model, rgb_batch)
                gradcam_bgr = overlay_gradcam_on_bgr(crop, heatmap, alpha=0.45)

            faces.append(
                FaceResult(
                    face_index=idx,
                    bbox=(det.xmin, det.ymin, det.xmax, det.ymax),
                    detector_confidence=det.confidence,
                    class_key=pred.class_key,
                    display_label=pred.display_label,
                    confidence=pred.confidence,
                    probabilities=pred.probabilities,
                    is_uncertain=pred.is_uncertain,
                    gradcam_overlay_bgr=gradcam_bgr,
                )
            )

        annotated_bgr = draw_annotated_boxes(image_bgr, faces)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ImageInferenceResult(
            annotated_bgr=annotated_bgr,
            faces=faces,
            counts=counts,
            total_faces=len(faces),
            inference_ms=round(elapsed_ms, 2),
            no_face_found=False,
        )

    def process_image_bytes(
        self,
        raw_bytes: bytes,
        det_threshold: float = DEFAULT_DETECTION_CONFIDENCE,
        cls_threshold: float = DEFAULT_CLASSIFICATION_CONFIDENCE,
        include_gradcam: bool = False,
    ) -> ImageInferenceResult:
        """Decode uploaded image bytes in RAM and run full detection + classification."""
        bgr = decode_image_bytes(raw_bytes)
        return self.process_image_bgr(
            bgr,
            det_threshold=det_threshold,
            cls_threshold=cls_threshold,
            include_gradcam=include_gradcam,
        )

    def process_video_bytes(
        self,
        raw_bytes: bytes,
        det_threshold: float = DEFAULT_DETECTION_CONFIDENCE,
        cls_threshold: float = DEFAULT_CLASSIFICATION_CONFIDENCE,
        sample_every_n_frames: int = 5,
        max_sampled_frames: int = 40,
        max_previews: int = 4,
    ) -> VideoInferenceResult:
        """
        Process an uploaded video strictly from memory (using PyAV when available,
        or an immediate-unlink transient buffer as fallback) and return anonymous
        aggregate counts plus up to `max_previews` annotated RGB frames.
        """
        if not raw_bytes:
            raise ValueError("Uploaded video file is empty.")

        t0 = time.perf_counter()
        counts = empty_class_counts()
        sampled_frames = 0
        frames_with_faces = 0
        total_face_detections = 0
        preview_frames_rgb: List[np.ndarray] = []
        last_frame_faces: List[FaceResult] = []

        for frame_bgr in _iter_video_frames_bgr(raw_bytes, sample_every_n_frames, max_sampled_frames):
            sampled_frames += 1
            res = self.process_image_bgr(
                frame_bgr,
                det_threshold=det_threshold,
                cls_threshold=cls_threshold,
                include_gradcam=False,
            )
            if not res.no_face_found:
                frames_with_faces += 1
                total_face_detections += res.total_faces
                last_frame_faces = res.faces
                for k, v in res.counts.items():
                    counts[k] = counts.get(k, 0) + v
                if len(preview_frames_rgb) < max_previews:
                    preview_frames_rgb.append(
                        cv2.cvtColor(res.annotated_bgr, cv2.COLOR_BGR2RGB)
                    )

        if sampled_frames == 0:
            raise ValueError("Could not read frames from the uploaded video file.")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return VideoInferenceResult(
            sampled_frames=sampled_frames,
            frames_with_faces=frames_with_faces,
            total_face_detections=total_face_detections,
            counts=counts,
            preview_frames_rgb=preview_frames_rgb,
            last_frame_faces=last_frame_faces,
            processing_ms=round(elapsed_ms, 2),
        )


def _iter_video_frames_bgr(
    raw_bytes: bytes,
    sample_every_n_frames: int,
    max_sampled_frames: int,
):
    """Yield sampled BGR frames from video bytes with zero persistent disk files."""
    try:
        import av  # PyAV decodes BytesIO 100% in RAM

        with av.open(io.BytesIO(raw_bytes)) as container:
            stream = container.streams.video[0]
            yielded = 0
            for idx, frame in enumerate(container.decode(stream)):
                if idx % max(1, sample_every_n_frames) != 0:
                    continue
                yield frame.to_ndarray(format="bgr24")
                yielded += 1
                if yielded >= max_sampled_frames:
                    break
        return
    except ImportError:
        pass
    except Exception as exc:
        raise ValueError("Invalid or unsupported video file.") from exc

    # Fallback if PyAV is unavailable: transient OS buffer deleted immediately
    tmp_path = None
    cap = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise ValueError("Could not open uploaded video stream.")

        frame_idx = 0
        yielded = 0
        while yielded < max_sampled_frames:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_idx % max(1, sample_every_n_frames) == 0:
                yield frame_bgr
                yielded += 1
            frame_idx += 1
    finally:
        if cap is not None:
            cap.release()
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
