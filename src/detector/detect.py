#!/usr/bin/env python3
"""
YOLOv8-based traffic sign detector.
Handles training on GTSDB and inference.
"""

import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

CKPT_DIR = Path("/home/fortwolf/projects/img_proj/outputs/checkpoints")
FIG_DIR = Path("/home/fortwolf/projects/img_proj/outputs/figures")
DATA_DIR = Path("/home/fortwolf/projects/img_proj/data/processed/detection")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def train_detector():
    """Train YOLOv8n on GTSDB."""
    from ultralytics import YOLO
    import yaml

    print("=" * 60)
    print("Training YOLOv8n Detector on GTSDB")
    print("=" * 60)

    done_marker = CKPT_DIR / ".detector_trained"
    if done_marker.exists():
        print("[SKIP] Detector already trained.")
        return str(CKPT_DIR / "detector_yolov8n" / "weights" / "best.pt")

    data_yaml = DATA_DIR / "data.yaml"
    if not data_yaml.exists():
        print(f"[ERROR] data.yaml not found: {data_yaml}")
        return None

    # Load YOLOv8n
    model = YOLO("yolov8n.pt")

    # Train
    results = model.train(
        data=str(data_yaml),
        epochs=50,
        batch=16,
        imgsz=640,
        device=0,
        workers=4,
        patience=20,
        project=str(CKPT_DIR),
        name="detector_yolov8n",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,
        warmup_epochs=3,
        amp=True,
        fliplr=0.0,  # Traffic signs not horizontally symmetric
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        mosaic=0.5,
        save_period=10,
        verbose=True,
    )

    # Find best checkpoint
    best_pt = CKPT_DIR / "detector_yolov8n" / "weights" / "best.pt"
    if best_pt.exists():
        print(f"\nBest checkpoint: {best_pt}")
        # Save training metrics
        metrics = {
            "map50": float(results.results_dict.get("metrics/mAP50(B)", 0)),
            "map50_95": float(results.results_dict.get("metrics/mAP50-95(B)", 0)),
            "precision": float(results.results_dict.get("metrics/precision(B)", 0)),
            "recall": float(results.results_dict.get("metrics/recall(B)", 0)),
        }
        with open(CKPT_DIR / "detector_results.json", 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"mAP50: {metrics['map50']:.4f}")
        done_marker.touch()
        return str(best_pt)
    else:
        print("[WARN] Best checkpoint not found")
        return None


def run_inference(img_path: str, model_path: str = None, conf_thresh: float = 0.25):
    """
    Run detector on a single image.
    Returns list of detections: [{bbox, confidence}]
    """
    from ultralytics import YOLO

    if model_path is None:
        model_path = str(CKPT_DIR / "detector_yolov8n" / "weights" / "best.pt")
        if not Path(model_path).exists():
            model_path = "yolov8n.pt"  # fallback pretrained

    model = YOLO(model_path)
    results = model(img_path, conf=conf_thresh, verbose=False)

    detections = []
    for r in results:
        for box in r.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            detections.append({
                'bbox': xyxy.tolist(),  # [x1, y1, x2, y2]
                'confidence': conf,
                'class': 0,  # single class: traffic_sign
            })

    return detections


def visualize_detections(img_path: str, detections: list, save_path: str = None):
    """Draw bounding boxes on image."""
    img = np.array(Image.open(img_path).convert('RGB'))
    fig, ax = plt.subplots(1, figsize=(10, 8))
    ax.imshow(img)

    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2, edgecolor='lime', facecolor='none'
        )
        ax.add_patch(rect)
        ax.text(x1, y1 - 5, f"Sign {det['confidence']:.2f}",
                color='lime', fontsize=10, fontweight='bold')

    ax.axis('off')
    ax.set_title(f"Detected {len(detections)} sign(s)", fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return save_path
    else:
        return fig


def crop_detections(img: np.ndarray, detections: list, padding: float = 0.1) -> list:
    """
    Crop detected regions from image.
    Returns list of (crop_array, detection) tuples.
    """
    crops = []
    h, w = img.shape[:2]
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det['bbox']]
        # Add padding
        pad_x = int((x2 - x1) * padding)
        pad_y = int((y2 - y1) * padding)
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w, x2 + pad_x)
        y2 = min(h, y2 + pad_y)
        crop = img[y1:y2, x1:x2]
        if crop.size > 0:
            crops.append((crop, det))
    return crops


if __name__ == "__main__":
    train_detector()
