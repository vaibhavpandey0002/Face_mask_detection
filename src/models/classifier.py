"""
Stage-2 Face Mask Classifier Wrapper.

Loads trained .keras models (Custom CNN, MobileNetV2, EfficientNetB0) and runs
batched RGB [0, 255] classification on cropped face regions in RAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.config import (
    CLASS_NAMES,
    DEFAULT_CLASSIFICATION_CONFIDENCE,
    DISPLAY_LABELS,
    IMAGE_SIZE,
    MODELS_DIR,
)


@dataclass(frozen=True)
class MaskClassification:
    """Prediction result for a single cropped face."""

    class_key: str
    display_label: str
    confidence: float
    probabilities: Dict[str, float]
    is_uncertain: bool


def discover_trained_models(models_dir: Path = MODELS_DIR) -> Dict[str, Path]:
    """
    Return a mapping of friendly display names -> .keras paths found locally,
    putting the recommended EfficientNetB0 model first when available.
    """
    candidates = {
        "EfficientNetB0 (Fine-Tuned)": models_dir / "efficientnet_b0.keras",
        "MobileNetV2 (Fine-Tuned)": models_dir / "mobilenet_v2.keras",
        "Custom CNN (Baseline)": models_dir / "custom_cnn.keras",
    }
    found = {label: path for label, path in candidates.items() if path.is_file()}
    # Include any additional custom .keras files if present
    if models_dir.is_dir():
        known_paths = set(candidates.values())
        for path in sorted(models_dir.glob("*.keras")):
            if path not in known_paths:
                found[path.stem] = path
    return found


def preprocess_face_crop(
    face_bgr: np.ndarray,
    target_size: Tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """
    Convert a BGR face crop into a float32 RGB image in [0.0, 255.0] resized
    to target_size. Model-specific scaling lives inside the Keras model.
    """
    if face_bgr is None or face_bgr.size == 0:
        raise ValueError("face_bgr must be a non-empty NumPy array.")
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, target_size, interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32)


class MaskClassifier:
    """Batched 3-class face mask classifier with confidence thresholding."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        model: Optional[Any] = None,
        model_name: str = "Unknown Model",
    ) -> None:
        self.model_path = model_path
        self.model_name = model_name

        if model is not None:
            self._model = model
            self._fast_infer = None
            return

        if model_path is None or not Path(model_path).is_file():
            raise FileNotFoundError(
                f"Trained classifier model not found: {model_path}. "
                "Run notebooks/colab_train_evaluate.ipynb on Google Colab and "
                "place the exported .keras files inside models/."
            )

        try:
            import tensorflow as tf
        except ImportError as exc:
            raise ImportError(
                "TensorFlow is required to load .keras models for inference. "
                "Install it with: pip install tensorflow"
            ) from exc

        self._model = tf.keras.models.load_model(str(model_path), compile=False)
        self._fast_infer = tf.function(
            lambda x: self._model(x, training=False),
            reduce_retracing=True,
        )

    @property
    def raw_model(self) -> Any:
        """Expose underlying Keras model (used by Grad-CAM explainability)."""
        return self._model

    def predict_batch(
        self,
        face_crops_bgr: List[np.ndarray],
        conf_threshold: float = DEFAULT_CLASSIFICATION_CONFIDENCE,
    ) -> List[MaskClassification]:
        """
        Classify a list of cropped BGR face images in one batched forward pass.
        Predictions with max probability < conf_threshold are marked 'uncertain'.
        """
        if not face_crops_bgr:
            return []

        batch_rgb = np.stack(
            [preprocess_face_crop(crop) for crop in face_crops_bgr],
            axis=0,
        )
        if self._fast_infer is not None:
            import tensorflow as tf

            probs_matrix = self._fast_infer(tf.convert_to_tensor(batch_rgb)).numpy().astype(np.float32)
        else:
            probs_matrix = np.asarray(self._model.predict(batch_rgb, verbose=0), dtype=np.float32)

        results: List[MaskClassification] = []
        for row in probs_matrix:
            row_probs = {
                cls_name: round(float(row[idx]), 4)
                for idx, cls_name in enumerate(CLASS_NAMES)
            }
            best_idx = int(np.argmax(row))
            best_prob = float(row[best_idx])
            best_class = CLASS_NAMES[best_idx]

            if best_prob < conf_threshold:
                results.append(
                    MaskClassification(
                        class_key="uncertain",
                        display_label="UNCERTAIN",
                        confidence=round(best_prob, 4),
                        probabilities=row_probs,
                        is_uncertain=True,
                    )
                )
            else:
                results.append(
                    MaskClassification(
                        class_key=best_class,
                        display_label=DISPLAY_LABELS[best_class],
                        confidence=round(best_prob, 4),
                        probabilities=row_probs,
                        is_uncertain=False,
                    )
                )
        return results
