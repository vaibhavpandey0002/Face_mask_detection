"""
Exploratory Data Analysis (EDA) and Data Quality Audit Module.

Checks a PASCAL VOC style Face Mask Detection dataset for:
1. Corrupt or unreadable image files.
2. Missing XML annotation files or malformed XML.
3. Invalid, out-of-bounds, or ultra-tiny bounding boxes.
4. Exact file duplicates (MD5 hash) and near-duplicate images (64-bit dHash).
5. Class distribution and imbalance ratio across face bounding boxes.

Run directly:
    python -m src.data.eda_and_clean --data-dir data/raw
"""

from __future__ import annotations

import argparse
import hashlib
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from src.config import CLASS_NAMES, MIN_FACE_PIXELS, RAW_DATA_DIR

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass
class FaceAnnotation:
    """Represents one validated face bounding box inside a source image."""

    image_id: str
    image_path: Path
    class_name: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    box_index: int


@dataclass
class AuditReport:
    """Structured summary produced by auditing the raw dataset."""

    total_images_found: int = 0
    valid_images: int = 0
    corrupt_images: List[str] = field(default_factory=list)
    missing_annotations: List[str] = field(default_factory=list)
    malformed_annotations: List[str] = field(default_factory=list)
    exact_duplicate_groups: List[List[str]] = field(default_factory=list)
    near_duplicate_pairs: List[Tuple[str, str, int]] = field(default_factory=list)
    invalid_boxes_skipped: int = 0
    unknown_labels_skipped: int = 0
    class_counts: Dict[str, int] = field(default_factory=dict)
    valid_annotations: List[FaceAnnotation] = field(default_factory=list)

    @property
    def imbalance_ratio(self) -> Optional[float]:
        """Ratio of largest class count to smallest non-zero class count."""
        counts = [c for c in self.class_counts.values() if c > 0]
        if len(counts) < 2:
            return None
        return round(max(counts) / min(counts), 2)


def compute_md5(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute MD5 hex digest to detect byte-identical duplicate images."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(image_bgr: np.ndarray, hash_size: int = 8) -> int:
    """
    Compute 64-bit difference hash (dHash) for near-duplicate image detection.

    Resizes to (hash_size + 1, hash_size) grayscale and compares adjacent
    horizontal pixel gradients. Hamming distance <= 4 usually indicates
    near-identical crops/re-encodings.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming_distance(h1: int, h2: int) -> int:
    """Return number of differing bits between two integer perceptual hashes."""
    return (h1 ^ h2).bit_count()


def find_image_and_annotation_dirs(data_dir: Path) -> Tuple[Path, Path]:
    """
    Resolve standard Kaggle directory layouts:
      - data_dir/images + data_dir/annotations
      - data_dir (images & xmls side-by-side)
    """
    images_dir = data_dir / "images"
    annotations_dir = data_dir / "annotations"
    if images_dir.is_dir() and annotations_dir.is_dir():
        return images_dir, annotations_dir
    return data_dir, data_dir


def verify_and_load_image(image_path: Path) -> Optional[np.ndarray]:
    """Verify image integrity with Pillow, then decode into BGR NumPy array."""
    try:
        with Image.open(image_path) as img:
            img.verify()
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return None
        return bgr
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def parse_voc_xml(
    xml_path: Path,
    image_path: Path,
    img_width: int,
    img_height: int,
) -> Tuple[List[FaceAnnotation], int, int]:
    """
    Parse PASCAL VOC XML and return validated FaceAnnotation objects.

    Returns:
        (annotations, invalid_boxes_skipped, unknown_labels_skipped)
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    image_id = image_path.stem

    annotations: List[FaceAnnotation] = []
    invalid_skipped = 0
    unknown_skipped = 0

    for idx, obj in enumerate(root.findall("object")):
        name_el = obj.find("name")
        bbox_el = obj.find("bndbox")
        if name_el is None or bbox_el is None or name_el.text is None:
            invalid_skipped += 1
            continue

        label = name_el.text.strip()
        if label not in CLASS_NAMES:
            unknown_skipped += 1
            continue

        try:
            xmin = int(float(bbox_el.findtext("xmin", default="0")))
            ymin = int(float(bbox_el.findtext("ymin", default="0")))
            xmax = int(float(bbox_el.findtext("xmax", default="0")))
            ymax = int(float(bbox_el.findtext("ymax", default="0")))
        except ValueError:
            invalid_skipped += 1
            continue

        # Clamp bounding box to valid image boundaries
        xmin = max(0, min(xmin, img_width - 1))
        ymin = max(0, min(ymin, img_height - 1))
        xmax = max(0, min(xmax, img_width))
        ymax = max(0, min(ymax, img_height))

        if (xmax - xmin) < MIN_FACE_PIXELS or (ymax - ymin) < MIN_FACE_PIXELS:
            invalid_skipped += 1
            continue

        annotations.append(
            FaceAnnotation(
                image_id=image_id,
                image_path=image_path,
                class_name=label,
                xmin=xmin,
                ymin=ymin,
                xmax=xmax,
                ymax=ymax,
                box_index=idx,
            )
        )

    return annotations, invalid_skipped, unknown_skipped


def audit_dataset(
    data_dir: Path,
    near_dup_threshold: int = 4,
    deduplicate_exact: bool = True,
) -> AuditReport:
    """
    Run full integrity, duplicate, bounding-box, and class-balance audit.

    Args:
        data_dir: Root directory containing raw dataset images and XMLs.
        near_dup_threshold: Max dHash Hamming distance flagged as near-duplicate.
        deduplicate_exact: If True, keep only the first image of exact MD5 duplicates.
    """
    report = AuditReport()
    images_dir, annotations_dir = find_image_and_annotation_dirs(data_dir)

    image_files = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    report.total_images_found = len(image_files)

    md5_map: Dict[str, List[Path]] = defaultdict(list)
    dhashes: List[Tuple[str, int]] = []
    class_counter: Counter[str] = Counter({c: 0 for c in CLASS_NAMES})

    for img_path in image_files:
        bgr = verify_and_load_image(img_path)
        if bgr is None:
            report.corrupt_images.append(img_path.name)
            continue

        md5 = compute_md5(img_path)
        md5_map[md5].append(img_path)
        is_exact_dup = len(md5_map[md5]) > 1
        if deduplicate_exact and is_exact_dup:
            continue

        xml_path = annotations_dir / f"{img_path.stem}.xml"
        if not xml_path.is_file():
            report.missing_annotations.append(img_path.name)
            continue

        img_h, img_w = bgr.shape[:2]
        try:
            anns, invalid_cnt, unknown_cnt = parse_voc_xml(
                xml_path=xml_path,
                image_path=img_path,
                img_width=img_w,
                img_height=img_h,
            )
        except ET.ParseError:
            report.malformed_annotations.append(xml_path.name)
            continue

        report.valid_images += 1
        report.invalid_boxes_skipped += invalid_cnt
        report.unknown_labels_skipped += unknown_cnt
        report.valid_annotations.extend(anns)
        for ann in anns:
            class_counter[ann.class_name] += 1

        dhash = compute_dhash(bgr)
        for prev_name, prev_hash in dhashes:
            dist = hamming_distance(dhash, prev_hash)
            if dist <= near_dup_threshold:
                report.near_duplicate_pairs.append((prev_name, img_path.name, dist))
        dhashes.append((img_path.name, dhash))

    report.exact_duplicate_groups = [
        [p.name for p in paths] for paths in md5_map.values() if len(paths) > 1
    ]
    report.class_counts = dict(class_counter)
    return report


def format_audit_report(report: AuditReport) -> str:
    """Create a human-readable summary of the dataset audit."""
    total_boxes = sum(report.class_counts.values())
    lines = [
        "=== DATASET AUDIT REPORT ===",
        f"Total image files scanned : {report.total_images_found}",
        f"Valid annotated images    : {report.valid_images}",
        f"Corrupt images            : {len(report.corrupt_images)}",
        f"Missing XML annotations   : {len(report.missing_annotations)}",
        f"Malformed XML annotations : {len(report.malformed_annotations)}",
        f"Exact duplicate groups    : {len(report.exact_duplicate_groups)}",
        f"Near-duplicate pairs      : {len(report.near_duplicate_pairs)}",
        f"Invalid/tiny boxes skipped: {report.invalid_boxes_skipped}",
        f"Unknown labels skipped    : {report.unknown_labels_skipped}",
        f"Total valid face boxes    : {total_boxes}",
        "Class distribution:",
    ]
    for cls_name in CLASS_NAMES:
        cnt = report.class_counts.get(cls_name, 0)
        pct = (100.0 * cnt / total_boxes) if total_boxes > 0 else 0.0
        lines.append(f"  - {cls_name:<24}: {cnt:5d} ({pct:5.2f}%)")
    if report.imbalance_ratio is not None:
        lines.append(f"Imbalance ratio (max/min) : {report.imbalance_ratio}:1")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Face Mask Detection raw dataset.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Path to raw dataset directory (containing images/ and annotations/).",
    )
    args = parser.parse_args()

    if not args.data_dir.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {args.data_dir}\n"
            "Download 'andrewmvd/face-mask-detection' from Kaggle into data/raw/ first."
        )

    report = audit_dataset(args.data_dir)
    print(format_audit_report(report))


if __name__ == "__main__":
    main()
