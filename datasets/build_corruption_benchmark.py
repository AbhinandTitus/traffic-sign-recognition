#!/usr/bin/env python3
"""
Build a reproducible corruption benchmark from GTSRB test data.
Generates corrupted versions at multiple severity levels with deterministic seeds.
"""

import os
import sys
import json
import random
import numpy as np
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance
import cv2
from tqdm import tqdm

# Reproducibility
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

GTSRB_TEST_DIR = Path("/home/fortwolf/projects/img_proj/data/raw/gtsrb/GTSRB/Final_Test/Images")
PROCESSED_DIR = Path("/home/fortwolf/projects/img_proj/data/processed")
CORRUPTION_DIR = PROCESSED_DIR / "corruption_benchmark"
SEVERITIES = [1, 2, 3]  # 1=mild, 2=moderate, 3=severe

CORRUPTION_PARAMS = {
    "gaussian_blur": {
        1: {"radius": 1.0},
        2: {"radius": 2.0},
        3: {"radius": 3.5},
    },
    "motion_blur": {
        1: {"kernel_size": 5},
        2: {"kernel_size": 10},
        3: {"kernel_size": 15},
    },
    "gaussian_noise": {
        1: {"std": 0.05},
        2: {"std": 0.10},
        3: {"std": 0.20},
    },
    "brightness": {
        1: {"factor": 0.6},
        2: {"factor": 0.4},
        3: {"factor": 0.2},
    },
    "contrast": {
        1: {"factor": 0.6},
        2: {"factor": 0.4},
        3: {"factor": 0.2},
    },
    "haze": {
        1: {"intensity": 0.3},
        2: {"intensity": 0.5},
        3: {"intensity": 0.7},
    },
    "jpeg_artifact": {
        1: {"quality": 40},
        2: {"quality": 20},
        3: {"quality": 5},
    },
}


def apply_gaussian_blur(img: np.ndarray, radius: float) -> np.ndarray:
    pil = Image.fromarray(img)
    blurred = pil.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.array(blurred)


def apply_motion_blur(img: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel = np.zeros((kernel_size, kernel_size))
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    return cv2.filter2D(img, -1, kernel)


def apply_gaussian_noise(img: np.ndarray, std: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0, std * 255, img.shape).astype(np.float32)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def apply_brightness(img: np.ndarray, factor: float) -> np.ndarray:
    pil = Image.fromarray(img)
    enhanced = ImageEnhance.Brightness(pil).enhance(factor)
    return np.array(enhanced)


def apply_contrast(img: np.ndarray, factor: float) -> np.ndarray:
    pil = Image.fromarray(img)
    enhanced = ImageEnhance.Contrast(pil).enhance(factor)
    return np.array(enhanced)


def apply_haze(img: np.ndarray, intensity: float) -> np.ndarray:
    """Simulate haze/fog effect by blending with white."""
    haze = np.ones_like(img, dtype=np.float32) * 240
    hazed = img.astype(np.float32) * (1 - intensity) + haze * intensity
    return np.clip(hazed, 0, 255).astype(np.uint8)


def apply_jpeg_artifact(img: np.ndarray, quality: int) -> np.ndarray:
    pil = Image.fromarray(img)
    import io
    buf = io.BytesIO()
    pil.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf))


def corrupt_image(img: np.ndarray, corruption_type: str, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Apply a specific corruption at a given severity."""
    params = CORRUPTION_PARAMS[corruption_type][severity]

    if corruption_type == "gaussian_blur":
        return apply_gaussian_blur(img, **params)
    elif corruption_type == "motion_blur":
        return apply_motion_blur(img, **params)
    elif corruption_type == "gaussian_noise":
        return apply_gaussian_noise(img, rng=rng, **params)
    elif corruption_type == "brightness":
        return apply_brightness(img, **params)
    elif corruption_type == "contrast":
        return apply_contrast(img, **params)
    elif corruption_type == "haze":
        return apply_haze(img, **params)
    elif corruption_type == "jpeg_artifact":
        return apply_jpeg_artifact(img, **params)
    else:
        raise ValueError(f"Unknown corruption: {corruption_type}")


def find_test_images() -> list:
    """Find all test images."""
    if not GTSRB_TEST_DIR.exists():
        print(f"[WARNING] Test dir not found: {GTSRB_TEST_DIR}")
        return []
    images = sorted(GTSRB_TEST_DIR.glob("*.ppm"))
    return images


def load_test_labels() -> dict:
    """Load GT labels for test images."""
    gt_path = Path("/home/fortwolf/projects/img_proj/data/raw/gtsrb") / "GT-final_test.csv"
    if not gt_path.exists():
        gt_path = Path("/home/fortwolf/projects/img_proj/data/raw/gtsrb") / "GTSRB_Final_Test_GT" / "GT-final_test.csv"
    if not gt_path.exists():
        # Search more broadly
        for p in Path("/home/fortwolf/projects/img_proj/data/raw/gtsrb").rglob("GT-final_test.csv"):
            gt_path = p
            break

    labels = {}
    if gt_path.exists():
        import csv
        with open(gt_path) as f:
            reader = csv.DictReader(f, delimiter=';')
            for row in reader:
                filename = row['Filename']
                label = int(row['ClassId'])
                labels[filename] = label
    return labels


def build_benchmark(max_images: int = None):
    """Build the corruption benchmark."""
    CORRUPTION_DIR.mkdir(parents=True, exist_ok=True)

    test_images = find_test_images()
    if not test_images:
        print("[WARNING] No test images found. Using processed test set fallback...")
        # Try processed test directory
        proc_test = PROCESSED_DIR / "test"
        if proc_test.exists():
            test_images = []
            for cls_dir in proc_test.iterdir():
                if cls_dir.is_dir():
                    test_images.extend(list(cls_dir.glob("*.png")) + list(cls_dir.glob("*.ppm")))
        if not test_images:
            print("[ERROR] Cannot find any test images to corrupt!")
            return {}

    labels = load_test_labels()
    print(f"Found {len(test_images)} test images")

    if max_images:
        # Deterministic subset
        rng_select = np.random.default_rng(SEED)
        idx = rng_select.choice(len(test_images), min(max_images, len(test_images)), replace=False)
        test_images = [test_images[i] for i in sorted(idx)]
        print(f"Using {len(test_images)} images for benchmark")

    metadata = {
        "seed": SEED,
        "num_images": len(test_images),
        "corruptions": list(CORRUPTION_PARAMS.keys()),
        "severities": SEVERITIES,
        "params": CORRUPTION_PARAMS,
    }

    # Process each corruption type and severity
    for corruption in CORRUPTION_PARAMS.keys():
        for severity in SEVERITIES:
            out_dir = CORRUPTION_DIR / corruption / f"severity_{severity}"
            out_dir.mkdir(parents=True, exist_ok=True)

            done_marker = out_dir / ".done"
            if done_marker.exists():
                print(f"  [SKIP] {corruption}/severity_{severity} already done")
                continue

            print(f"  Processing: {corruption} severity {severity}...")
            # Each image gets its own deterministic RNG based on seed + image index
            for i, img_path in enumerate(tqdm(test_images, desc=f"{corruption} s{severity}", leave=False)):
                img_rng = np.random.default_rng(SEED + i)
                try:
                    img = np.array(Image.open(img_path).convert('RGB'))
                    corrupted = corrupt_image(img, corruption, severity, img_rng)
                    out_path = out_dir / (img_path.stem + ".png")
                    Image.fromarray(corrupted).save(out_path)
                except Exception as e:
                    print(f"    [WARN] Failed {img_path.name}: {e}")

            done_marker.touch()

    # Save metadata
    meta_path = CORRUPTION_DIR / "metadata.json"
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\n[DONE] Corruption benchmark built at: {CORRUPTION_DIR}")
    print(f"  Corruptions: {list(CORRUPTION_PARAMS.keys())}")
    print(f"  Severities: {SEVERITIES}")
    print(f"  Images per set: {len(test_images)}")
    return metadata


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-images", type=int, default=None,
                        help="Max test images to use (None = all)")
    args = parser.parse_args()
    build_benchmark(max_images=args.max_images)
