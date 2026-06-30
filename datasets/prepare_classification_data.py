#!/usr/bin/env python3
"""
Prepare GTSRB dataset for classification training.
Creates train/val/test splits, class mappings, and metadata.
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
import pandas as pd
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from collections import defaultdict

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

RAW_TRAIN_DIR = Path("/home/fortwolf/projects/img_proj/data/raw/gtsrb/GTSRB/Final_Training/Images")
RAW_TEST_DIR = Path("/home/fortwolf/projects/img_proj/data/raw/gtsrb/GTSRB/Final_Test/Images")
GT_CSV = Path("/home/fortwolf/projects/img_proj/data/raw/gtsrb/GT-final_test.csv")

PROCESSED_DIR = Path("/home/fortwolf/projects/img_proj/data/processed")
TRAIN_DIR = PROCESSED_DIR / "train"
VAL_DIR = PROCESSED_DIR / "val"
TEST_DIR = PROCESSED_DIR / "test"
META_DIR = Path("/home/fortwolf/projects/img_proj/data/metadata")
FIG_DIR = Path("/home/fortwolf/projects/img_proj/outputs/figures")

for d in [TRAIN_DIR, VAL_DIR, TEST_DIR, META_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

VAL_SPLIT = 0.15
IMG_SIZE = (48, 48)  # Standardize to 48x48 for training

# GTSRB class names (43 classes)
CLASS_NAMES = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 metric tons",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 metric tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 metric tons",
}

# Speed limit classes (main specialist classes)
SPEED_LIMIT_CLASSES = list(range(9))  # 0-8
# Add related confusable classes
SPECIALIST_CLASSES = SPEED_LIMIT_CLASSES + [9, 10, 15, 16, 32, 41, 42]


def load_gtsrb_csv(csv_path: Path) -> list:
    """Load annotation from GTSRB CSV."""
    annotations = []
    with open(csv_path) as f:
        reader = csv.DictReader(f, delimiter=';')
        for row in reader:
            annotations.append(row)
    return annotations


def resize_and_save(src_path: Path, dst_path: Path, size: tuple = IMG_SIZE):
    """Resize image and save as PNG."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        return
    try:
        img = Image.open(src_path).convert('RGB')
        img = img.resize(size, Image.LANCZOS)
        img.save(dst_path, 'PNG')
    except Exception as e:
        print(f"  [WARN] Failed to process {src_path}: {e}")


def prepare_train_val_split():
    """Prepare training and validation data from GTSRB train set."""
    print("Preparing train/val split...")
    class_counts = defaultdict(int)
    train_records = []
    val_records = []

    for cls_idx in range(43):
        cls_dir = RAW_TRAIN_DIR / f"{cls_idx:05d}"
        if not cls_dir.exists():
            print(f"  [WARN] Class dir not found: {cls_dir}")
            continue

        # Load CSV annotation for this class
        csv_file = cls_dir / f"GT-{cls_idx:05d}.csv"
        if not csv_file.exists():
            print(f"  [WARN] CSV not found: {csv_file}")
            continue

        annotations = load_gtsrb_csv(csv_file)
        random.shuffle(annotations)

        val_count = max(1, int(len(annotations) * VAL_SPLIT))
        val_anns = annotations[:val_count]
        train_anns = annotations[val_count:]

        for ann in train_anns:
            src = cls_dir / ann['Filename']
            dst = TRAIN_DIR / f"{cls_idx:05d}" / (src.stem + ".png")
            resize_and_save(src, dst)
            train_records.append({
                'filename': str(dst.relative_to(PROCESSED_DIR)),
                'class_id': cls_idx,
                'class_name': CLASS_NAMES[cls_idx],
                'split': 'train'
            })
            class_counts[cls_idx] += 1

        for ann in val_anns:
            src = cls_dir / ann['Filename']
            dst = VAL_DIR / f"{cls_idx:05d}" / (src.stem + ".png")
            resize_and_save(src, dst)
            val_records.append({
                'filename': str(dst.relative_to(PROCESSED_DIR)),
                'class_id': cls_idx,
                'class_name': CLASS_NAMES[cls_idx],
                'split': 'val'
            })

    print(f"  Train: {len(train_records)} images")
    print(f"  Val: {len(val_records)} images")
    return train_records, val_records, class_counts


def prepare_test_split():
    """Prepare test data using official GTSRB test set with GT."""
    print("Preparing test split...")
    test_records = []

    if not GT_CSV.exists():
        print(f"  [WARN] GT CSV not found: {GT_CSV}")
        return test_records

    # Load GT
    labels = {}
    with open(GT_CSV) as f:
        reader = csv.DictReader(f, delimiter=';')
        for row in reader:
            labels[row['Filename']] = int(row['ClassId'])

    for img_name, cls_idx in tqdm(labels.items(), desc="Test images"):
        src = RAW_TEST_DIR / img_name
        if not src.exists():
            continue
        dst = TEST_DIR / f"{cls_idx:05d}" / (src.stem + ".png")
        resize_and_save(src, dst)
        test_records.append({
            'filename': str(dst.relative_to(PROCESSED_DIR)),
            'class_id': cls_idx,
            'class_name': CLASS_NAMES[cls_idx],
            'split': 'test'
        })

    print(f"  Test: {len(test_records)} images")
    return test_records


def save_class_distribution_plot(class_counts: dict, split: str = "train"):
    """Save class distribution bar chart."""
    classes = sorted(class_counts.keys())
    counts = [class_counts[c] for c in classes]

    fig, ax = plt.subplots(figsize=(16, 5))
    bars = ax.bar(classes, counts, color='steelblue', alpha=0.7, edgecolor='white')
    ax.set_xlabel('Class ID', fontsize=12)
    ax.set_ylabel('Number of Images', fontsize=12)
    ax.set_title(f'GTSRB {split.capitalize()} Set Class Distribution', fontsize=14)
    ax.set_xticks(classes)
    ax.set_xticklabels([str(c) for c in classes], rotation=90, fontsize=8)

    # Mark speed limit classes
    for bar, cls in zip(bars, classes):
        if cls in SPEED_LIMIT_CLASSES:
            bar.set_color('tomato')
            bar.set_alpha(0.8)

    ax.legend(handles=[
        plt.Rectangle((0,0),1,1, color='steelblue', alpha=0.7, label='Other signs'),
        plt.Rectangle((0,0),1,1, color='tomato', alpha=0.8, label='Speed limit signs')
    ])
    plt.tight_layout()
    save_path = FIG_DIR / f"class_distribution_{split}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def save_sample_grid(split_dir: Path, split: str, n_classes: int = 10, samples_per_class: int = 5):
    """Save a sample grid showing examples from multiple classes."""
    fig, axes = plt.subplots(n_classes, samples_per_class, figsize=(samples_per_class * 2, n_classes * 2))

    # Select random classes
    class_dirs = sorted([d for d in split_dir.iterdir() if d.is_dir()])
    selected_classes = class_dirs[:n_classes] if len(class_dirs) >= n_classes else class_dirs

    for row_idx, cls_dir in enumerate(selected_classes):
        cls_id = int(cls_dir.name)
        imgs = sorted(list(cls_dir.glob("*.png")))[:samples_per_class]

        for col_idx in range(samples_per_class):
            ax = axes[row_idx, col_idx]
            ax.axis('off')
            if col_idx < len(imgs):
                try:
                    img = Image.open(imgs[col_idx]).convert('RGB')
                    ax.imshow(img)
                except:
                    pass
            if col_idx == 0:
                name = CLASS_NAMES.get(cls_id, str(cls_id))[:20]
                ax.set_title(f"C{cls_id}: {name}", fontsize=7, pad=2)

    plt.suptitle(f'GTSRB {split.capitalize()} Sample Grid', fontsize=12, y=1.01)
    plt.tight_layout()
    save_path = FIG_DIR / f"sample_grid_{split}.png"
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    print("=" * 60)
    print("Preparing GTSRB Classification Data")
    print("=" * 60)

    # Check markers
    done_marker = PROCESSED_DIR / ".classification_prepared"
    if done_marker.exists():
        print("[SKIP] Classification data already prepared.")
        return

    train_records, val_records, class_counts = prepare_train_val_split()
    test_records = prepare_test_split()

    all_records = train_records + val_records + test_records

    # Save metadata
    df = pd.DataFrame(all_records)
    df.to_csv(META_DIR / "gtsrb_labels.csv", index=False)
    print(f"\nSaved metadata: {META_DIR / 'gtsrb_labels.csv'}")

    # Save class mapping
    class_mapping = {str(k): v for k, v in CLASS_NAMES.items()}
    with open(META_DIR / "class_mapping.json", 'w') as f:
        json.dump(class_mapping, f, indent=2)

    # Save specialist class info
    specialist_info = {
        "speed_limit_classes": SPEED_LIMIT_CLASSES,
        "specialist_classes": SPECIALIST_CLASSES,
        "specialist_class_names": {str(k): CLASS_NAMES[k] for k in SPECIALIST_CLASSES}
    }
    with open(META_DIR / "specialist_classes.json", 'w') as f:
        json.dump(specialist_info, f, indent=2)

    # Compute test class counts
    test_counts = defaultdict(int)
    for r in test_records:
        test_counts[r['class_id']] += 1

    # Figures
    print("\nGenerating figures...")
    if class_counts:
        save_class_distribution_plot(class_counts, "train")
    if test_counts:
        save_class_distribution_plot(test_counts, "test")

    print("\nGenerating sample grids...")
    if TRAIN_DIR.exists() and list(TRAIN_DIR.iterdir()):
        save_sample_grid(TRAIN_DIR, "train")
    if TEST_DIR.exists() and list(TEST_DIR.iterdir()):
        save_sample_grid(TEST_DIR, "test")

    # Summary
    summary = {
        "total_train": len(train_records),
        "total_val": len(val_records),
        "total_test": len(test_records),
        "num_classes": 43,
        "img_size": IMG_SIZE,
        "val_split": VAL_SPLIT,
        "seed": SEED,
        "specialist_classes": SPECIALIST_CLASSES,
        "speed_limit_classes": SPEED_LIMIT_CLASSES
    }
    with open(META_DIR / "dataset_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nDataset Summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    done_marker.touch()
    print("\n[DONE] Classification data prepared.")


if __name__ == "__main__":
    main()
