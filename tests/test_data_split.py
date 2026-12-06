"""
Unit tests for Phase 1: Data Audit, Duplicate/Corrupt Handling,
Leakage-Free Splitting, Class Weights, and Training Augmentation.
"""

from pathlib import Path
import shutil

import cv2
import numpy as np
import pytest

from src.data.eda_and_clean import audit_dataset
from src.data.prepare_dataset import (
    augment_training_image,
    compute_balanced_class_weights,
    export_cropped_splits,
    split_annotations_leakage_free,
)


def _write_synthetic_sample(
    images_dir: Path,
    ann_dir: Path,
    stem: str,
    boxes: list[tuple[str, int, int, int, int]],
    seed_offset: int = 0,
) -> Path:
    """Create a synthetic RGB image and matching PASCAL VOC XML annotation."""
    rng = np.random.default_rng(100 + seed_offset)
    img = rng.integers(30, 220, size=(240, 320, 3), dtype=np.uint8)
    img_path = images_dir / f"{stem}.png"
    cv2.imwrite(str(img_path), img)

    objects_xml = []
    for label, xmin, ymin, xmax, ymax in boxes:
        objects_xml.append(
            f"""
    <object>
        <name>{label}</name>
        <bndbox>
            <xmin>{xmin}</xmin>
            <ymin>{ymin}</ymin>
            <xmax>{xmax}</xmax>
            <ymax>{ymax}</ymax>
        </bndbox>
    </object>"""
        )

    xml_content = f"""<annotation>
    <filename>{stem}.png</filename>
    <size>
        <width>320</width>
        <height>240</height>
        <depth>3</depth>
    </size>
    {''.join(objects_xml)}
</annotation>"""
    (ann_dir / f"{stem}.xml").write_text(xml_content, encoding="utf-8")
    return img_path


def test_audit_catches_corrupt_and_exact_duplicates(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    ann_dir = tmp_path / "annotations"
    images_dir.mkdir()
    ann_dir.mkdir()

    # Valid image
    orig = _write_synthetic_sample(
        images_dir, ann_dir, "img_01", [("with_mask", 20, 20, 100, 120)], seed_offset=1
    )

    # Exact byte-identical duplicate
    dup_path = images_dir / "img_01_copy.png"
    shutil.copyfile(orig, dup_path)
    shutil.copyfile(ann_dir / "img_01.xml", ann_dir / "img_01_copy.xml")

    # Corrupt image
    (images_dir / "corrupt.png").write_bytes(b"not a valid png")

    report = audit_dataset(tmp_path, deduplicate_exact=True)
    assert report.total_images_found == 3
    assert report.valid_images == 1
    assert report.corrupt_images == ["corrupt.png"]
    assert len(report.exact_duplicate_groups) == 1
    assert report.class_counts["with_mask"] == 1


def test_leakage_free_split_and_class_weights(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    ann_dir = tmp_path / "annotations"
    images_dir.mkdir()
    ann_dir.mkdir()

    # Create 12 multi-face images spanning all 3 classes
    for i in range(12):
        boxes = [
            ("with_mask", 10, 10, 80, 90),
            ("with_mask", 100, 10, 170, 90),
            ("without_mask" if i % 2 == 0 else "with_mask", 190, 10, 260, 90),
        ]
        if i in {0, 3, 6, 9}:
            boxes.append(("mask_weared_incorrect", 50, 110, 130, 200))
        _write_synthetic_sample(images_dir, ann_dir, f"crowd_{i:02d}", boxes, seed_offset=i)

    report = audit_dataset(tmp_path)
    splits = split_annotations_leakage_free(report.valid_annotations)

    train_ids = {a.image_id for a in splits["train"]}
    val_ids = {a.image_id for a in splits["val"]}
    test_ids = {a.image_id for a in splits["test"]}

    # Zero image_id leakage across splits
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    total_split_boxes = sum(len(v) for v in splits.values())
    assert total_split_boxes == len(report.valid_annotations)

    # Minority class should receive a strictly larger balanced class weight
    weights = compute_balanced_class_weights(splits["train"])
    # CLASS_NAMES = ["mask_weared_incorrect", "with_mask", "without_mask"]
    assert weights[0] > weights[1]

    # Verify cropped export creates expected folder hierarchy and manifest
    out_dir = tmp_path / "processed"
    summary = export_cropped_splits(splits, out_dir, target_size=(64, 64))
    assert (out_dir / "split_manifest.json").is_file()
    assert sum(summary["train"].values()) == len(splits["train"])


def test_training_augmentation_preserves_shape() -> None:
    rng = np.random.default_rng(42)
    sample = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
    augmented = augment_training_image(sample, rng)
    assert augmented.shape == sample.shape
    assert augmented.dtype == np.uint8
    assert not np.array_equal(augmented, sample)
