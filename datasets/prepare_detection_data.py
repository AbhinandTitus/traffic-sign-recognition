#!/usr/bin/env python3
"""
Prepare GTSDB dataset for YOLOv8 detection training.
Converts annotations to YOLO format (normalized cx, cy, w, h).
"""

import os
import sys
import csv
import json
import shutil
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from PIL import Image
from tqdm import tqdm

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

GTSDB_DIR = Path("/home/fortwolf/projects/img_proj/data/raw/gtsdb/FullIJCNN2013")
DETECTION_DIR = Path("/home/fortwolf/projects/img_proj/data/processed/detection")
FIG_DIR = Path("/home/fortwolf/projects/img_proj/outputs/figures")
META_DIR = Path("/home/fortwolf/projects/img_proj/data/metadata")

TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1


def load_gtsdb_annotations(gt_path: Path) -> dict:
    """
    Load GTSDB ground truth.
    Format: Filename;LeftCol;TopRow;RightCol;BottomRow;ClassID
    """
    annotations = {}
    with open(gt_path) as f:
        reader = csv.reader(f, delimiter=';')
        for row in reader:
            if len(row) < 6:
                continue
            filename = row[0].strip()
            try:
                x1, y1, x2, y2 = int(row[1]), int(row[2]), int(row[3]), int(row[4])
                cls_id = int(row[5])
            except ValueError:
                continue

            if filename not in annotations:
                annotations[filename] = []
            annotations[filename].append({
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'class_id': cls_id
            })
    return annotations


def xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h):
    """Convert absolute xyxy to normalized YOLO cx cy w h."""
    cx = (x1 + x2) / 2 / img_w
    cy = (y1 + y2) / 2 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return cx, cy, w, h


def create_yolo_dataset():
    """Convert GTSDB to YOLO format and create train/val/test split."""
    if not GTSDB_DIR.exists():
        print(f"[ERROR] GTSDB not found at {GTSDB_DIR}")
        return False

    gt_path = GTSDB_DIR / "gt.txt"
    if not gt_path.exists():
        print(f"[ERROR] GT file not found: {gt_path}")
        return False

    done_marker = DETECTION_DIR / ".detection_prepared"
    if done_marker.exists():
        print("[SKIP] Detection data already prepared.")
        return True

    annotations = load_gtsdb_annotations(gt_path)
    print(f"Loaded annotations for {len(annotations)} images")

    # Get all PPM images
    all_images = sorted(GTSDB_DIR.glob("*.ppm"))
    print(f"Total GTSDB images: {len(all_images)}")

    # Split
    random.shuffle(all_images)
    n_train = int(len(all_images) * TRAIN_SPLIT)
    n_val = int(len(all_images) * VAL_SPLIT)
    train_imgs = all_images[:n_train]
    val_imgs = all_images[n_train:n_train + n_val]
    test_imgs = all_images[n_train + n_val:]

    splits = {'train': train_imgs, 'val': val_imgs, 'test': test_imgs}

    # YOLO format: images/ and labels/ subdirectories
    for split_name, split_imgs in splits.items():
        img_out = DETECTION_DIR / split_name / "images"
        lbl_out = DETECTION_DIR / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path in tqdm(split_imgs, desc=f"Processing {split_name}"):
            # Copy/convert image to JPEG
            dst_img = img_out / (img_path.stem + ".jpg")
            if not dst_img.exists():
                try:
                    img = Image.open(img_path).convert('RGB')
                    img_w, img_h = img.size
                    img.save(dst_img, 'JPEG', quality=95)
                except Exception as e:
                    print(f"  [WARN] Failed to convert {img_path}: {e}")
                    continue
            else:
                img = Image.open(img_path)
                img_w, img_h = img.size

            # Write YOLO labels
            dst_lbl = lbl_out / (img_path.stem + ".txt")
            ann_key = img_path.name
            if ann_key in annotations and not dst_lbl.exists():
                with open(dst_lbl, 'w') as f:
                    for ann in annotations[ann_key]:
                        cx, cy, w, h = xyxy_to_yolo(
                            ann['x1'], ann['y1'], ann['x2'], ann['y2'],
                            img_w, img_h
                        )
                        # Map to binary: 0=sign (single class for detector)
                        f.write(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
            elif not dst_lbl.exists():
                dst_lbl.touch()  # Empty label = no signs

    # Save YOLO data.yaml
    yaml_content = f"""path: {DETECTION_DIR}
train: train/images
val: val/images
test: test/images

nc: 1
names: ['traffic_sign']
"""
    yaml_path = DETECTION_DIR / "data.yaml"
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    # Summary
    summary = {
        "train": len(train_imgs),
        "val": len(val_imgs),
        "test": len(test_imgs),
        "annotated_images": len(annotations),
        "total_annotations": sum(len(v) for v in annotations.values()),
    }
    with open(DETECTION_DIR / "split_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nDetection dataset split:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"  YOLO data.yaml: {yaml_path}")

    done_marker.touch()
    return True


def save_sample_detections():
    """Save sample images with bounding boxes."""
    gt_path = GTSDB_DIR / "gt.txt"
    if not gt_path.exists():
        return

    annotations = load_gtsdb_annotations(gt_path)
    annotated = [(k, v) for k, v in annotations.items() if len(v) > 0]
    if not annotated:
        return

    n_samples = min(6, len(annotated))
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, (fname, anns) in enumerate(annotated[:n_samples]):
        img_path = GTSDB_DIR / fname
        if not img_path.exists():
            continue
        img = np.array(Image.open(img_path).convert('RGB'))
        axes[idx].imshow(img)
        for ann in anns:
            x1, y1, x2, y2 = ann['x1'], ann['y1'], ann['x2'], ann['y2']
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2, edgecolor='red', facecolor='none'
            )
            axes[idx].add_patch(rect)
            axes[idx].text(x1, y1 - 5, f"C{ann['class_id']}", color='red', fontsize=10)
        axes[idx].axis('off')
        axes[idx].set_title(fname, fontsize=8)

    plt.suptitle("GTSDB Sample Detections", fontsize=14)
    plt.tight_layout()
    save_path = FIG_DIR / "gtsdb_sample_detections.png"
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def main():
    print("=" * 60)
    print("Preparing GTSDB Detection Data")
    print("=" * 60)

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    success = create_yolo_dataset()
    if success:
        print("\nGenerating sample detection figures...")
        save_sample_detections()

    print("\n[DONE] Detection data preparation complete.")


if __name__ == "__main__":
    main()
