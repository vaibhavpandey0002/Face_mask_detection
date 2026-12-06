"""
Centralized configuration for the Face Mask Detection System.

Keeping all paths, class labels, colors, and hyperparameters in one module
ensures training (Colab), evaluation, tests, and the Streamlit UI stay
100% synchronized.
"""

from pathlib import Path
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Project Directory Layout
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
FACE_DETECTOR_DIR: Path = MODELS_DIR / "face_detector"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"

# OpenCV Zoo YuNet ONNX Face Detector (MIT License, ~230 KB, OpenCV 4.8+ & 5.0+)
YUNET_MODEL_FILENAME: str = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL: str = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

# ---------------------------------------------------------------------------
# Dataset & Class Definitions (Kaggle: andrewmvd/face-mask-detection, CC0)
# ---------------------------------------------------------------------------
DATASET_NAME: str = "andrewmvd/face-mask-detection"
DATASET_LICENSE: str = "CC0: Public Domain"

# Canonical class order used across training, Keras class_indices, and inference
CLASS_NAMES: List[str] = [
    "mask_weared_incorrect",
    "with_mask",
    "without_mask",
]

# Human-readable labels (always shown alongside color for accessibility)
DISPLAY_LABELS: Dict[str, str] = {
    "with_mask": "MASK",
    "without_mask": "NO MASK",
    "mask_weared_incorrect": "INCORRECT MASK",
}

# Semantic UI Colors (Hex for Streamlit/CSS, BGR for OpenCV bounding boxes)
CLASS_COLORS_HEX: Dict[str, str] = {
    "with_mask": "#16A34A",             # Green
    "without_mask": "#DC2626",          # Red
    "mask_weared_incorrect": "#D97706", # Amber
    "uncertain": "#64748B",             # Slate Gray (below confidence threshold)
}

CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "with_mask": (74, 163, 22),         # Green in BGR
    "without_mask": (38, 38, 220),      # Red in BGR
    "mask_weared_incorrect": (6, 119, 217),  # Amber in BGR
    "uncertain": (139, 116, 100),       # Slate Gray in BGR
}

# ---------------------------------------------------------------------------
# Image, Split & Training Hyperparameters
# ---------------------------------------------------------------------------
IMAGE_SIZE: Tuple[int, int] = (224, 224)
RANDOM_SEED: int = 42

TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# Padding added around ground-truth / detected face bounding boxes before crop
BBOX_MARGIN_RATIO: float = 0.08
# Minimum cropped face side length (pixels) to filter ultra-tiny noisy annotations
MIN_FACE_PIXELS: int = 16

# Default thresholds for runtime inference
DEFAULT_DETECTION_CONFIDENCE: float = 0.50
DEFAULT_CLASSIFICATION_CONFIDENCE: float = 0.50
