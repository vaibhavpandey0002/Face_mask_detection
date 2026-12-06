"""
Grad-CAM (Gradient-weighted Class Activation Mapping) Explainability Module.

Answers a critical viva question: "How do you know your CNN is actually
looking at the nose/mouth/mask region and not background artifacts?"

Handles both:
  - Flat sequential/functional CNNs (e.g., CustomCNN_Baseline)
  - Nested transfer-learning models (e.g., MobileNetV2_Transfer, EfficientNetB0_Transfer)
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import cv2
import numpy as np


def normalize_heatmap(raw_cam: np.ndarray) -> np.ndarray:
    """Apply ReLU and min-max normalize a 2D CAM array into [0.0, 1.0]."""
    cam = np.maximum(raw_cam, 0.0)
    max_val = float(np.max(cam))
    if max_val <= 1e-8:
        return np.zeros_like(cam, dtype=np.float32)
    return (cam / max_val).astype(np.float32)


def overlay_gradcam_on_bgr(
    image_bgr: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Resize a [0, 1] Grad-CAM heatmap to match `image_bgr` and blend a
    COLORMAP_JET overlay cleanly in memory.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("image_bgr must be a non-empty array.")

    h, w = image_bgr.shape[:2]
    heatmap_resized = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap_uint8 = np.uint8(np.clip(heatmap_resized * 255.0, 0, 255))
    colored_cam = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    blended = cv2.addWeighted(image_bgr, 1.0 - alpha, colored_cam, alpha, 0.0)
    return blended


def _find_backbone_and_head_layers(model: Any) -> Tuple[Optional[Any], list[Any]]:
    """
    Inspect `model` to detect if it wraps a nested backbone submodel
    (like mobilenetv2 / efficientnetb0) followed by head layers.
    """
    import tensorflow as tf

    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            return layer, model.layers[idx + 1 :]
    return None, []


def _find_last_spatial_layer(model_or_backbone: Any) -> str:
    """Find the final layer with a 4D feature map output (batch, H, W, C)."""
    for layer in reversed(model_or_backbone.layers):
        out_shape = getattr(layer, "output_shape", None)
        if out_shape is None and hasattr(layer, "output"):
            out_shape = getattr(layer.output, "shape", None)
        if out_shape is not None and len(out_shape) == 4:
            return layer.name
    raise ValueError(f"No 4D convolutional/feature layer found in {model_or_backbone.name}.")


def compute_gradcam_heatmap(
    model: Any,
    rgb_batch: np.ndarray,
    class_index: Optional[int] = None,
) -> Tuple[np.ndarray, int, float]:
    """
    Compute a normalized 2D Grad-CAM heatmap for a single image batch (1, H, W, 3)
    in [0, 255] RGB float32 format.

    Returns:
        (heatmap_0_to_1, predicted_class_idx, confidence)
    """
    import tensorflow as tf

    img_tensor = tf.cast(rgb_batch, tf.float32)
    backbone, head_layers = _find_backbone_and_head_layers(model)

    if backbone is None:
        # Flat CNN (e.g., CustomCNN_Baseline)
        last_conv_name = _find_last_spatial_layer(model)
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv_name).output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(img_tensor, training=False)
            if isinstance(preds, (list, tuple)):
                preds = preds[0]
            if class_index is None:
                class_index = int(tf.argmax(preds[0]))
            class_score = preds[:, class_index]
    else:
        # Nested transfer-learning model (e.g., MobileNetV2 or EfficientNetB0)
        # Re-route input -> optional pre-backbone rescaling -> backbone -> head
        backbone_idx = model.layers.index(backbone)
        pre_layers = model.layers[1:backbone_idx]  # skip InputLayer

        with tf.GradientTape() as tape:
            x = img_tensor
            for layer in pre_layers:
                x = layer(x, training=False)
            conv_outputs = backbone(x, training=False)
            tape.watch(conv_outputs)

            y = conv_outputs
            for layer in head_layers:
                y = layer(y, training=False)
            preds = y

            if class_index is None:
                class_index = int(tf.argmax(preds[0]))
            class_score = preds[:, class_index]

    grads = tape.gradient(class_score, conv_outputs)
    # Global average pooling of gradients across spatial (H, W) dimensions
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    weighted_sum = tf.reduce_sum(conv_map * pooled_grads, axis=-1)

    heatmap = normalize_heatmap(weighted_sum.numpy())
    confidence = float(preds[0, class_index].numpy())
    return heatmap, class_index, confidence
