#!/usr/bin/env python3
"""
Download GTSRB (German Traffic Sign Recognition Benchmark) dataset.
Source: https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/
"""

import os
import sys
import zipfile
import hashlib
import urllib.request
from pathlib import Path
from tqdm import tqdm

# Dataset URLs
GTSRB_TRAIN_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Training_Images.zip"
GTSRB_TEST_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_Images.zip"
GTSRB_TEST_GT_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_GT.zip"

RAW_DIR = Path("/home/fortwolf/projects/img_proj/data/raw/gtsrb")
RAW_DIR.mkdir(parents=True, exist_ok=True)


class DownloadProgress(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url: str, dest: Path, desc: str = "") -> bool:
    """Download a file with progress bar. Returns True on success."""
    if dest.exists():
        print(f"  [SKIP] Already exists: {dest.name}")
        return True

    print(f"  Downloading {desc or dest.name}...")
    try:
        with DownloadProgress(unit='B', unit_scale=True, miniters=1, desc=dest.name) as t:
            urllib.request.urlretrieve(url, dest, reporthook=t.update_to)
        print(f"  [OK] Downloaded {dest.name} ({dest.stat().st_size / 1024**2:.1f} MB)")
        return True
    except Exception as e:
        print(f"  [FAIL] Could not download {url}: {e}")
        if dest.exists():
            dest.unlink()
        return False


def extract_zip(zip_path: Path, extract_to: Path) -> bool:
    """Extract a zip file. Returns True on success."""
    if not zip_path.exists():
        print(f"  [SKIP] Zip not found: {zip_path}")
        return False

    done_marker = extract_to / f".{zip_path.stem}_extracted"
    if done_marker.exists():
        print(f"  [SKIP] Already extracted: {zip_path.name}")
        return True

    print(f"  Extracting {zip_path.name}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(extract_to)
        done_marker.touch()
        print(f"  [OK] Extracted {zip_path.name}")
        return True
    except Exception as e:
        print(f"  [FAIL] Could not extract {zip_path.name}: {e}")
        return False


def count_gtsrb_images() -> dict:
    """Count images in GTSRB directory."""
    counts = {}
    train_dir = RAW_DIR / "GTSRB" / "Final_Training" / "Images"
    if train_dir.exists():
        total = sum(len(list(d.glob("*.ppm"))) for d in train_dir.iterdir() if d.is_dir())
        counts["train"] = total
        counts["num_classes"] = sum(1 for d in train_dir.iterdir() if d.is_dir())

    test_dir = RAW_DIR / "GTSRB" / "Final_Test" / "Images"
    if test_dir.exists():
        counts["test"] = len(list(test_dir.glob("*.ppm")))

    return counts


def main():
    print("=" * 60)
    print("GTSRB Dataset Download")
    print("=" * 60)

    # Download training images
    train_zip = RAW_DIR / "GTSRB_Final_Training_Images.zip"
    success_train = download_file(GTSRB_TRAIN_URL, train_zip, "GTSRB Training Images (~267 MB)")

    # Download test images
    test_zip = RAW_DIR / "GTSRB_Final_Test_Images.zip"
    success_test = download_file(GTSRB_TEST_URL, test_zip, "GTSRB Test Images (~84 MB)")

    # Download test ground truth
    test_gt_zip = RAW_DIR / "GTSRB_Final_Test_GT.zip"
    success_gt = download_file(GTSRB_TEST_GT_URL, test_gt_zip, "GTSRB Test Ground Truth")

    if not (success_train or success_test):
        print("\n[ERROR] Both training and test downloads failed. Check network connectivity.")
        sys.exit(1)

    # Extract
    print("\nExtracting archives...")
    if success_train:
        extract_zip(train_zip, RAW_DIR)
    if success_test:
        extract_zip(test_zip, RAW_DIR)
    if success_gt:
        extract_zip(test_gt_zip, RAW_DIR)

    # Count
    counts = count_gtsrb_images()
    print("\nDataset Summary:")
    for k, v in counts.items():
        print(f"  {k}: {v}")

    print("\n[DONE] GTSRB download complete.")
    print(f"Location: {RAW_DIR}")
    return counts


if __name__ == "__main__":
    main()
