#!/usr/bin/env python3
"""
Download GTSDB (German Traffic Sign Detection Benchmark) dataset.
Source: https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/
"""

import os
import sys
import zipfile
import urllib.request
from pathlib import Path
from tqdm import tqdm

GTSDB_URL = "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/FullIJCNN2013.zip"
RAW_DIR = Path("/home/fortwolf/projects/img_proj/data/raw/gtsdb")
RAW_DIR.mkdir(parents=True, exist_ok=True)


class DownloadProgress(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url: str, dest: Path) -> bool:
    if dest.exists():
        print(f"  [SKIP] Already exists: {dest.name}")
        return True
    print(f"  Downloading {dest.name}...")
    try:
        with DownloadProgress(unit='B', unit_scale=True, miniters=1, desc=dest.name) as t:
            urllib.request.urlretrieve(url, dest, reporthook=t.update_to)
        print(f"  [OK] Downloaded {dest.name} ({dest.stat().st_size / 1024**2:.1f} MB)")
        return True
    except Exception as e:
        print(f"  [FAIL] {e}")
        if dest.exists():
            dest.unlink()
        return False


def extract_zip(zip_path: Path, extract_to: Path) -> bool:
    done_marker = extract_to / f".{zip_path.stem}_extracted"
    if done_marker.exists():
        print(f"  [SKIP] Already extracted: {zip_path.name}")
        return True
    if not zip_path.exists():
        return False
    print(f"  Extracting {zip_path.name}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(extract_to)
        done_marker.touch()
        print(f"  [OK] Extracted")
        return True
    except Exception as e:
        print(f"  [FAIL] {e}")
        return False


def main():
    print("=" * 60)
    print("GTSDB Dataset Download")
    print("=" * 60)

    zip_path = RAW_DIR / "FullIJCNN2013.zip"
    success = download_file(GTSDB_URL, zip_path)

    if not success:
        print("[WARNING] GTSDB download failed. Detector will use pretrained YOLOv8n.")
        print("This is documented in STATUS.md as a fallback.")
        # Create marker so downstream knows
        (RAW_DIR / "GTSDB_UNAVAILABLE.txt").write_text(
            "GTSDB download failed. Using pretrained YOLOv8n as fallback.\n"
        )
        return False

    extract_zip(zip_path, RAW_DIR)

    # Count images
    img_dir = RAW_DIR / "FullIJCNN2013"
    if img_dir.exists():
        ppm_count = len(list(img_dir.glob("*.ppm")))
        print(f"\nGTSDB images: {ppm_count}")
        # Check annotation file
        gt_file = img_dir / "gt.txt"
        if gt_file.exists():
            with open(gt_file) as f:
                ann_count = sum(1 for _ in f)
            print(f"GTSDB annotations: {ann_count}")

    print(f"\n[DONE] GTSDB at: {RAW_DIR}")
    return True


if __name__ == "__main__":
    main()
