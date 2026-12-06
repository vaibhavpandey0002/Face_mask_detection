"""
Public CC0 Dataset Downloader for `andrewmvd/face-mask-detection`.

Downloads and extracts the official PASCAL VOC annotated dataset (images/ and
annotations/) into data/raw/ so local or Colab training runs cleanly.
"""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

from src.config import RAW_DATA_DIR

KAGGLE_PUBLIC_ZIP_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/andrewmvd/face-mask-detection"
)


def download_and_extract_dataset(raw_dir: Path = RAW_DATA_DIR) -> Path:
    """Download public CC0 dataset zip and extract into `raw_dir`."""
    images_dir = raw_dir / "images"
    ann_dir = raw_dir / "annotations"
    if images_dir.is_dir() and ann_dir.is_dir() and any(images_dir.iterdir()):
        print(f"Dataset already present at: {raw_dir}")
        return raw_dir

    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "face-mask-detection.zip"

    print(f"Downloading public CC0 dataset from {KAGGLE_PUBLIC_ZIP_URL} ...")
    req = urllib.request.Request(
        KAGGLE_PUBLIC_ZIP_URL,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp, open(zip_path, "wb") as out:
        shutil.copyfileobj(resp, out)

    print(f"Downloaded {zip_path.stat().st_size / (1024 * 1024):.1f} MB. Extracting...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    zip_path.unlink(missing_ok=True)

    assert images_dir.is_dir() and ann_dir.is_dir(), (
        f"Expected images/ and annotations/ inside {raw_dir}"
    )
    print(f"Extracted dataset cleanly into {raw_dir}")
    return raw_dir


if __name__ == "__main__":
    download_and_extract_dataset()
