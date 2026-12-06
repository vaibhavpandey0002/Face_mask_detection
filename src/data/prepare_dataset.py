"""
Leakage-Free Dataset Preparation, Face Cropping, Class Weighting, and
Training-Only Augmentation Pipeline.

Why split by image_id BEFORE cropping?
  A single crowd photo often has 5-15 faces sharing identical lighting, camera
  angle, and background. Splitting crops randomly would leak that photo across
  train and test sets, artificially inflating accuracy. Grouping by image_id
  guarantees zero leakage.

Run directly:
    python -m src.data.prepare_dataset --raw-dir data/raw --out-dir data/processed
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    BBOX_MARGIN_RATIO,
    CLASS_NAMES,
    IMAGE_SIZE,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from src.data.eda_and_clean import FaceAnnotation, audit_dataset, format_audit_report


def crop_face_with_margin(
    image_bgr: np.ndarray,
    xmin: int,
    ymin: int,
    xmax: int,
    ymax: int,
    margin_ratio: float = BBOX_MARGIN_RATIO,
) -> np.ndarray:
    """
    Crop a face bounding box with a small proportional margin for chin/forehead
    context, clipped safely to image bounds.
    """
    img_h, img_w = image_bgr.shape[:2]
    box_w = xmax - xmin
    box_h = ymax - ymin
    pad_x = int(round(box_w * margin_ratio))
    pad_y = int(round(box_h * margin_ratio))

    x1 = max(0, xmin - pad_x)
    y1 = max(0, ymin - pad_y)
    x2 = min(img_w, xmax + pad_x)
    y2 = min(img_h, ymax + pad_y)
    return image_bgr[y1:y2, x1:x2]


def _assign_group_stratification_label(
    anns: List[FaceAnnotation],
    global_counts: Dict[str, int],
) -> str:
    """
    Assign each image_id a single stratification label equal to the RAREST
    class present inside that image. This ensures minority classes (such as
    mask_weared_incorrect) are proportionally represented in train, val, and test.
    """
    present_classes = {a.class_name for a in anns}
    return min(present_classes, key=lambda c: global_counts.get(c, 0))


def split_annotations_leakage_free(
    annotations: List[FaceAnnotation],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
) -> Dict[str, List[FaceAnnotation]]:
    """
    Group annotations by image_id and perform a stratified 3-way split.

    Raises:
        AssertionError: If ratios do not sum to 1.0 or any image_id leaks across splits.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    by_image: Dict[str, List[FaceAnnotation]] = defaultdict(list)
    global_counts: Counter[str] = Counter()
    for ann in annotations:
        by_image[ann.image_id].append(ann)
        global_counts[ann.class_name] += 1

    image_ids = sorted(by_image.keys())
    if len(image_ids) < 3:
        raise ValueError("Need at least 3 distinct images to split into train/val/test.")

    group_labels = [
        _assign_group_stratification_label(by_image[img_id], global_counts)
        for img_id in image_ids
    ]

    # Use stratification only when every stratum has at least 2 images
    label_freq = Counter(group_labels)
    stratify_first = group_labels if min(label_freq.values()) >= 2 else None

    train_ids, temp_ids, _, temp_labels = train_test_split(
        image_ids,
        group_labels,
        train_size=train_ratio,
        random_state=seed,
        stratify=stratify_first,
    )

    relative_val = val_ratio / (val_ratio + test_ratio)
    temp_freq = Counter(temp_labels)
    stratify_second = temp_labels if min(temp_freq.values()) >= 2 else None

    val_ids, test_ids = train_test_split(
        temp_ids,
        train_size=relative_val,
        random_state=seed,
        stratify=stratify_second,
    )

    # Strict zero-leakage verification
    train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
    assert train_set.isdisjoint(val_set), "Data leakage detected between train and val!"
    assert train_set.isdisjoint(test_set), "Data leakage detected between train and test!"
    assert val_set.isdisjoint(test_set), "Data leakage detected between val and test!"

    return {
        "train": [ann for img_id in train_ids for ann in by_image[img_id]],
        "val": [ann for img_id in val_ids for ann in by_image[img_id]],
        "test": [ann for img_id in test_ids for ann in by_image[img_id]],
    }


def compute_balanced_class_weights(
    train_annotations: List[FaceAnnotation],
    damp_power: float = 1.0,
) -> Dict[int, float]:
    """
    Compute balanced class weights from TRAINING labels only so the loss
    function penalizes errors on minority classes more heavily.

    `damp_power` in (0, 1] applies power damping (e.g., 0.5 for square-root
    smoothing) when extreme class imbalance (e.g., 24:1) destabilizes gradients.
    """
    label_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    y_train = np.array([label_to_idx[a.class_name] for a in train_annotations])
    present_indices = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=present_indices,
        y=y_train,
    )
    if damp_power != 1.0:
        weights = np.power(weights, damp_power)
    return {int(cls_idx): round(float(w), 4) for cls_idx, w in zip(present_indices, weights)}


def augment_training_image(image_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Apply realistic training-only augmentations (never applied to val/test!):
      1. Random horizontal flip
      2. Random rotation (-15 to +15 degrees)
      3. Random zoom (0.90x to 1.15x)
      4. Random brightness jitter (-20% to +20%)
      5. Occasional mild Gaussian blur (simulating motion/focus blur)
    """
    out = image_bgr.copy()
    h, w = out.shape[:2]

    # 1. Horizontal flip
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)

    # 2. Rotation + 3. Zoom via single affine warp (avoids double interpolation blur)
    angle = float(rng.uniform(-15.0, 15.0))
    scale = float(rng.uniform(0.90, 1.15))
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    out = cv2.warpAffine(
        out,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    # 4. Brightness adjustment
    brightness_factor = float(rng.uniform(0.80, 1.20))
    out = np.clip(out.astype(np.float32) * brightness_factor, 0, 255).astype(np.uint8)

    # 5. Mild Gaussian blur (30% probability)
    if rng.random() < 0.3:
        ksize = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (ksize, ksize), sigmaX=0)

    return out


def export_cropped_splits(
    splits: Dict[str, List[FaceAnnotation]],
    out_dir: Path,
    target_size: Tuple[int, int] = IMAGE_SIZE,
) -> Dict[str, Dict[str, int]]:
    """
    Crop face boxes from source images and write into train/val/test class folders.
    Saves split_manifest.json with class counts and image IDs for reproducibility.
    """
    summary: Dict[str, Dict[str, int]] = {}
    manifest_ids: Dict[str, List[str]] = {}
    image_cache: Dict[Path, np.ndarray] = {}

    for split_name, anns in splits.items():
        counts = {cls_name: 0 for cls_name in CLASS_NAMES}
        split_img_ids = sorted({a.image_id for a in anns})
        manifest_ids[split_name] = split_img_ids

        for cls_name in CLASS_NAMES:
            (out_dir / split_name / cls_name).mkdir(parents=True, exist_ok=True)

        for ann in anns:
            if ann.image_path not in image_cache:
                img = cv2.imread(str(ann.image_path), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                # Keep cache bounded to 1 image at a time for low RAM usage
                image_cache.clear()
                image_cache[ann.image_path] = img

            img_bgr = image_cache[ann.image_path]
            crop = crop_face_with_margin(
                img_bgr, ann.xmin, ann.ymin, ann.xmax, ann.ymax
            )
            if crop.size == 0:
                continue

            resized = cv2.resize(crop, target_size, interpolation=cv2.INTER_AREA)
            out_file = (
                out_dir
                / split_name
                / ann.class_name
                / f"{ann.image_id}_face_{ann.box_index}.png"
            )
            cv2.imwrite(str(out_file), resized)
            counts[ann.class_name] += 1

        summary[split_name] = counts

    class_weights = compute_balanced_class_weights(splits["train"])
    manifest = {
        "split_counts": summary,
        "class_weights": class_weights,
        "image_ids_per_split": manifest_ids,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare leakage-free face crops.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=PROCESSED_DATA_DIR)
    args = parser.parse_args()

    if not args.raw_dir.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {args.raw_dir}\n"
            "Download 'andrewmvd/face-mask-detection' into data/raw/ first."
        )

    report = audit_dataset(args.raw_dir)
    print(format_audit_report(report))

    splits = split_annotations_leakage_free(report.valid_annotations)
    summary = export_cropped_splits(splits, args.out_dir)
    weights = compute_balanced_class_weights(splits["train"])

    print("\n=== LEAKAGE-FREE SPLIT SUMMARY ===")
    for split_name, counts in summary.items():
        print(f"{split_name.upper():<5} -> {counts} (total: {sum(counts.values())})")
    print(f"Computed Train Class Weights: {weights}")
    print(f"Saved crops & manifest to: {args.out_dir}")


if __name__ == "__main__":
    main()
