#!/usr/bin/env python3
"""
Generate paper-quality figures for the project.
Architecture diagram, pipeline overview, and result figures.
"""

import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

FIG_DIR = Path("/home/fortwolf/projects/img_proj/outputs/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, label, color='lightblue', fontsize=9, text_color='black'):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle="round,pad=0.02", facecolor=color,
                          edgecolor='darkgray', linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x, y, label, ha='center', va='center', fontsize=fontsize,
            color=text_color, fontweight='bold', wrap=True)


def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color='gray', lw=1.5))


def generate_architecture_diagram():
    """Generate system architecture diagram."""
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # Input image
    draw_box(ax, 1.2, 4, 1.8, 1.0, "Input\nImage", '#E8F4FD')

    # YOLOv8 Detector
    draw_box(ax, 3.2, 4, 1.8, 1.0, "YOLOv8n\nDetector", '#FDF2E9')
    draw_arrow(ax, 2.1, 4, 2.3, 4)

    # Sign Crop
    draw_box(ax, 5.0, 4, 1.4, 0.8, "Sign\nCrop(s)", '#E9F7EF')
    draw_arrow(ax, 4.1, 4, 4.3, 4)

    # Expert 1
    draw_box(ax, 7.0, 6.0, 2.0, 1.0, "Expert 1\n(EfficientNet-B0)\nSymbol Expert", '#D5F5E3')
    draw_arrow(ax, 5.7, 4.2, 6.0, 5.5)

    # Expert 2
    draw_box(ax, 7.0, 2.0, 2.0, 1.0, "Expert 2\n(EfficientNet-B0)\nSpeed-Limit Specialist", '#FADBD8')
    draw_arrow(ax, 5.7, 3.8, 6.0, 2.5)

    # Degradation Features
    draw_box(ax, 7.0, 4.0, 2.0, 0.9, "Degradation\nFeature\nExtractor", '#FEF9E7')
    draw_arrow(ax, 5.7, 4.0, 6.0, 4.0)

    # Degradation-Aware Fusion
    draw_box(ax, 10.0, 4.0, 2.0, 1.5,
             "Degradation-Aware\nFusion MLP\n(Gate + MLP)", '#E8DAEF', fontsize=8)
    draw_arrow(ax, 8.0, 6.0, 9.0, 4.5)
    draw_arrow(ax, 8.0, 2.0, 9.0, 3.5)
    draw_arrow(ax, 8.0, 4.0, 9.0, 4.0)

    # Temperature Scaling
    draw_box(ax, 12.2, 5.5, 1.8, 0.8, "Temperature\nScaling", '#D6EAF8')
    draw_arrow(ax, 11.0, 4.5, 11.5, 5.2)

    # Output
    draw_box(ax, 12.2, 4.0, 1.8, 1.2, "Output:\nClass + Conf\n+ Abstain?", '#D5F5E3', fontsize=8)
    draw_arrow(ax, 11.0, 4.0, 11.3, 4.0)
    draw_arrow(ax, 12.2, 5.1, 12.2, 4.6)

    # Labels
    ax.text(7.0, 6.7, "Logits", ha='center', fontsize=7, color='gray')
    ax.text(7.0, 1.3, "Logits", ha='center', fontsize=7, color='gray')
    ax.text(7.0, 3.4, "Features", ha='center', fontsize=7, color='gray')

    # Confidence badge
    ax.add_patch(patches.FancyBboxPatch((11.3, 5.4), 1.8, 0.8,
                 boxstyle="round,pad=0.02", facecolor='lightyellow', edgecolor='orange', lw=1))
    ax.text(12.2, 5.8, "T=1.074", ha='center', va='center', fontsize=7, color='darkorange')

    ax.set_title(
        "Degradation-Aware Multi-Expert Fusion for Robust Traffic Sign Recognition",
        fontsize=13, fontweight='bold', pad=15
    )
    plt.tight_layout()
    save_path = FIG_DIR / "architecture_diagram.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {save_path}")


def generate_pipeline_overview():
    """Generate pipeline overview figure."""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.axis('off')

    stages = [
        ("GTSRB\nDataset", '#AED6F1', 1.0),
        ("Data\nPreparation", '#A9DFBF', 2.5),
        ("Expert\nTraining", '#F9E79F', 4.0),
        ("Degradation\nBenchmark", '#F5CBA7', 5.5),
        ("Fusion\nTraining", '#D7BDE2', 7.0),
        ("Calibration", '#FADBD8', 8.5),
        ("Evaluation\n& Figures", '#D5F5E3', 10.0),
        ("Streamlit\nDemo UI", '#A9DFBF', 11.5),
    ]

    for i, (label, color, x) in enumerate(stages):
        draw_box(ax, x, 2.0, 1.2, 1.4, label, color, fontsize=8)
        if i < len(stages) - 1:
            draw_arrow(ax, x + 0.6, 2.0, stages[i+1][2] - 0.6, 2.0)

    ax.set_title("Project Pipeline Overview", fontsize=13, fontweight='bold', pad=10)
    plt.tight_layout()
    save_path = FIG_DIR / "pipeline_overview.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {save_path}")


def generate_failure_case_panel():
    """Generate example failure cases visualization."""
    test_dir = Path("/home/fortwolf/projects/img_proj/data/processed/test")
    corruption_dir = Path("/home/fortwolf/projects/img_proj/data/processed/corruption_benchmark")

    if not test_dir.exists():
        print("[SKIP] Test dir not found for failure case panel")
        return

    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    fig.suptitle("Clean vs. Corrupted Traffic Signs (Example Cases)", fontsize=14, y=0.98)

    # Show clean images vs corrupted
    cls_dirs = sorted([d for d in test_dir.iterdir() if d.is_dir()])[:5]
    corruption_types = ["gaussian_blur", "gaussian_noise", "jpeg_artifact"]

    row_labels = ["Clean", "Blur (s3)", "Noise (s3)", "JPEG (s3)"]

    for col_idx, cls_dir in enumerate(cls_dirs[:5]):
        cls_id = int(cls_dir.name)
        imgs = list(cls_dir.glob("*.png"))[:1]
        if not imgs:
            continue
        img_name = imgs[0].stem

        # Clean
        ax = axes[0, col_idx]
        try:
            from PIL import Image as PILImage
            img = PILImage.open(imgs[0]).convert('RGB')
            ax.imshow(img)
        except:
            ax.text(0.5, 0.5, "N/A", ha='center', va='center', transform=ax.transAxes)
        ax.axis('off')
        if col_idx == 0:
            ax.set_ylabel("Clean", fontsize=10)
        ax.set_title(f"C{cls_id}", fontsize=8)

        # Corrupted rows
        for row_idx, (corr_type, sev) in enumerate([
            ("gaussian_blur", 3), ("gaussian_noise", 3)
        ]):
            corr_path = corruption_dir / corr_type / f"severity_{sev}" / (img_name + ".png")
            if corr_path.exists():
                try:
                    from PIL import Image as PILImage
                    img_c = PILImage.open(corr_path).convert('RGB')
                    axes[row_idx + 1, col_idx].imshow(img_c)
                except:
                    pass
            axes[row_idx + 1, col_idx].axis('off')

    # Add corruption labels on left
    for ax, label in zip(axes[:, 0], row_labels):
        ax.set_ylabel(label, fontsize=10, fontweight='bold')

    plt.tight_layout(rect=[0.05, 0, 1, 0.97])
    save_path = FIG_DIR / "failure_case_panel.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def generate_sample_detections():
    """Generate sample detection visualization from GTSDB."""
    gtsdb_dir = Path("/home/fortwolf/projects/img_proj/data/raw/gtsdb/FullIJCNN2013")
    det_dir = Path("/home/fortwolf/projects/img_proj/outputs/checkpoints/detector_yolov8n")

    if not gtsdb_dir.exists():
        print("[SKIP] GTSDB not found")
        return

    # Load GT annotations
    gt_path = gtsdb_dir / "gt.txt"
    if not gt_path.exists():
        return

    import csv
    annotations = {}
    with open(gt_path) as f:
        reader = csv.reader(f, delimiter=';')
        for row in reader:
            if len(row) >= 6:
                fname = row[0].strip()
                try:
                    x1, y1, x2, y2, cls = int(row[1]), int(row[2]), int(row[3]), int(row[4]), int(row[5])
                    if fname not in annotations:
                        annotations[fname] = []
                    annotations[fname].append((x1, y1, x2, y2, cls))
                except:
                    pass

    # Find images with annotations
    from PIL import Image as PILImage
    import numpy as np

    annotated = [(k, v) for k, v in annotations.items() if len(v) >= 2][:6]
    if not annotated:
        annotated = list(annotations.items())[:6]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, (fname, anns) in enumerate(annotated[:6]):
        img_path = gtsdb_dir / fname
        if not img_path.exists():
            continue
        img = np.array(PILImage.open(img_path).convert('RGB'))
        axes[idx].imshow(img)
        for x1, y1, x2, y2, cls in anns:
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2, edgecolor='lime', facecolor='none'
            )
            axes[idx].add_patch(rect)
            axes[idx].text(x1, y1 - 8, f"C{cls}", color='lime',
                          fontsize=9, fontweight='bold',
                          bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.5))
        axes[idx].axis('off')
        axes[idx].set_title(fname, fontsize=8)

    plt.suptitle("GTSDB Sample Detections (GT Annotations)", fontsize=14)
    plt.tight_layout()
    save_path = FIG_DIR / "sample_detections.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def main():
    print("=" * 60)
    print("Generating Paper Figures")
    print("=" * 60)

    generate_architecture_diagram()
    generate_pipeline_overview()
    generate_failure_case_panel()
    generate_sample_detections()

    print(f"\n[DONE] Figures saved to: {FIG_DIR}")
    print("Files generated:")
    for f in sorted(FIG_DIR.glob("*.png")):
        size_kb = f.stat().st_size / 1024
        print(f"  {f.name} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
