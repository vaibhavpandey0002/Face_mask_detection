"""
Model Architectures, Training-Only Keras Augmentation, Fine-Tuning Helpers,
and Training Callbacks.

All three models share a uniform input contract:
  - Input shape : (224, 224, 3) float32 RGB in range [0.0, 255.0]
  - Output shape: (3,) softmax probabilities ordered by src.config.CLASS_NAMES:
                  ["mask_weared_incorrect", "with_mask", "without_mask"]

Keeping model-specific pixel scaling INSIDE each model using built-in
tf.keras.layers.Rescaling prevents silent train/inference preprocessing bugs
and avoids Lambda layers that can fail safe deserialization.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

from src.config import CLASS_NAMES, IMAGE_SIZE


def _require_tf():
    """Import TensorFlow lazily so non-TF environments can still run Stage-1/data tests."""
    try:
        import tensorflow as tf
        return tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for model building/training. "
            "Run training on Google Colab or install tensorflow locally."
        ) from exc


def build_custom_cnn(
    input_shape: Tuple[int, int, int] = (*IMAGE_SIZE, 3),
    num_classes: int = len(CLASS_NAMES),
) -> Any:
    """
    Build a 4-block custom CNN baseline from scratch.

    Design rationale (viva points):
      - Rescaling(1/255) normalizes [0, 255] pixels to [0, 1].
      - BatchNormalization stabilizes gradients and speeds up convergence.
      - GlobalAveragePooling2D dramatically reduces parameters vs Flatten(),
        preventing overfitting on ~4k face crops and enabling clean Grad-CAM.
      - Dropout(0.4 / 0.3) regularizes the classification head.
    """
    tf = _require_tf()
    layers = tf.keras.layers

    inputs = tf.keras.Input(shape=input_shape, name="rgb_image")
    x = layers.Rescaling(1.0 / 255.0, name="rescale_0_1")(inputs)

    for block_idx, filters in enumerate([16, 32, 64, 128], start=1):
        x = layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            name=f"conv_block{block_idx}",
        )(x)
        x = layers.BatchNormalization(name=f"bn_block{block_idx}")(x)
        x = layers.ReLU(name=f"relu_block{block_idx}")(x)
        x = layers.MaxPooling2D(pool_size=2, name=f"pool_block{block_idx}")(x)

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.4, name="head_dropout_1")(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.3, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="CustomCNN_Baseline")


def _build_transfer_model(
    backbone_name: str,
    input_shape: Tuple[int, int, int] = (*IMAGE_SIZE, 3),
    num_classes: int = len(CLASS_NAMES),
    trainable_backbone: bool = False,
) -> Tuple[Any, Any]:
    """
    Shared builder for MobileNetV2 and EfficientNetB0 transfer-learning models.

    Returns:
        (full_model, backbone_submodel) so fine-tuning can selectively unfreeze
        top layers of the backbone cleanly.
    """
    tf = _require_tf()
    layers = tf.keras.layers

    inputs = tf.keras.Input(shape=input_shape, name="rgb_image")

    if backbone_name == "mobilenet_v2":
        # MobileNetV2 expects [-1, 1] range
        x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_rescale")(inputs)
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet",
        )
        model_title = "MobileNetV2_Transfer"
    elif backbone_name == "efficientnet_b0":
        # Keras EfficientNetB0 includes its own [0, 255] Rescaling layer internally
        x = inputs
        backbone = tf.keras.applications.EfficientNetB0(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet",
        )
        model_title = "EfficientNetB0_Transfer"
    else:
        raise ValueError(f"Unsupported backbone_name: {backbone_name}")

    backbone.trainable = trainable_backbone

    # Pass training=False during feature extraction & BN-frozen fine-tuning
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.35, name="head_dropout_1")(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.25, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=model_title)
    return model, backbone


def build_mobilenet_v2(
    input_shape: Tuple[int, int, int] = (*IMAGE_SIZE, 3),
    num_classes: int = len(CLASS_NAMES),
) -> Tuple[Any, Any]:
    """Build MobileNetV2 transfer-learning classifier with frozen ImageNet base."""
    return _build_transfer_model("mobilenet_v2", input_shape, num_classes, trainable_backbone=False)


def build_efficientnet_b0(
    input_shape: Tuple[int, int, int] = (*IMAGE_SIZE, 3),
    num_classes: int = len(CLASS_NAMES),
) -> Tuple[Any, Any]:
    """Build EfficientNetB0 transfer-learning classifier with frozen ImageNet base."""
    return _build_transfer_model("efficientnet_b0", input_shape, num_classes, trainable_backbone=False)


def unfreeze_top_layers_for_finetuning(
    model: Any,
    backbone: Any,
    num_layers_to_unfreeze: int = 30,
    fine_tune_lr: float = 1e-5,
) -> Any:
    """
    Stage-2 fine-tuning helper:
      1. Unfreeze only the top `num_layers_to_unfreeze` layers of `backbone`.
      2. Keep all BatchNormalization layers frozen so mini-batch variance does
         not corrupt pretrained ImageNet running statistics.
      3. Recompile with a low learning rate (1e-5) to prevent catastrophic forgetting.
    """
    tf = _require_tf()
    backbone.trainable = True
    freeze_until = max(0, len(backbone.layers) - num_layers_to_unfreeze)

    for idx, layer in enumerate(backbone.layers):
        if idx < freeze_until or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_keras_train_augmentation():
    """
    Build a training-only Keras augmentation pipeline covering all 5 required
    transforms: horizontal flip, rotation, zoom, brightness, and mild Gaussian blur.
    """
    tf = _require_tf()
    layers = tf.keras.layers

    spatial_and_brightness = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(factor=0.08),        # ~ +/-14.4 degrees
            layers.RandomZoom(height_factor=0.12),
            layers.RandomBrightness(factor=0.20, value_range=(0.0, 255.0)),
        ],
        name="train_augmentation",
    )

    # Fixed 3x3 normalized Gaussian kernel for occasional mild blur
    kernel_1d = tf.constant([1.0, 2.0, 1.0], dtype=tf.float32)
    kernel_2d = tf.tensordot(kernel_1d, kernel_1d, axes=0) / 16.0
    blur_kernel = tf.reshape(kernel_2d, (3, 3, 1, 1))
    blur_kernel = tf.tile(blur_kernel, [1, 1, 3, 1])  # depthwise for 3 RGB channels

    def apply_train_aug(images: Any, labels: Any) -> Tuple[Any, Any]:
        aug = spatial_and_brightness(images, training=True)
        # Apply 3x3 Gaussian blur with 25% probability per batch
        do_blur = tf.less(tf.random.uniform([]), 0.25)
        blurred = tf.nn.depthwise_conv2d(
            aug,
            blur_kernel,
            strides=[1, 1, 1, 1],
            padding="SAME",
        )
        aug = tf.cond(do_blur, lambda: blurred, lambda: aug)
        aug = tf.clip_by_value(aug, 0.0, 255.0)
        return aug, labels

    return apply_train_aug


def build_callbacks(checkpoint_path: Path, monitor: str = "val_loss") -> List[Any]:
    """Standard callbacks: EarlyStopping, ReduceLROnPlateau, and ModelCheckpoint."""
    tf = _require_tf()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor=monitor,
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
    ]
