#!/usr/bin/env python3
"""
Corruption Robustness Comparison: Expert 1 (EfficientNet-B0) vs Full Fusion System.

Runs inference on every corrupted test image variant and compares accuracy.
Generates CSV, heatmap figure, bar chart figure, and LaTeX table.
"""

import sys
import os
import csv
import json
import io
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance
import cv2
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path("/home/fortwolf/projects/img_proj")
CKPT_DIR     = PROJECT_ROOT / "outputs" / "checkpoints"
FIGURE_DIR   = PROJECT_ROOT / "outputs" / "figures"
TABLE_DIR    = PROJECT_ROOT / "outputs" / "tables"
CORRUPTION_DIR = PROJECT_ROOT / "data" / "processed" / "corruption_benchmark"
GT_CSV_PATH  = PROJECT_ROOT / "data" / "raw" / "gtsrb" / "GT-final_test.csv"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_ROOT))

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")

GTSRB_MEAN = [0.3398, 0.3117, 0.3210]
GTSRB_STD  = [0.2755, 0.2643, 0.2712]
IMG_SIZE   = 48
BATCH_SIZE = 64
NUM_CLASSES = 43
NUM_SPECIALIST_CLASSES = 16
SPECIALIST_CLASS_IDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 32, 41, 42]
TEMPERATURE = 1.0741857290267944  # from calibration_results.json

CORRUPTIONS = [
    "gaussian_blur",
    "motion_blur",
    "gaussian_noise",
    "brightness",
    "contrast",
    "haze",
    "jpeg_artifact",
]
SEVERITIES = [1, 2, 3]

# ─────────────────────────────────────────────────────────────────────────────
# Model architectures (self-contained re-implementations matching src/)
# ─────────────────────────────────────────────────────────────────────────────
import timm


class SymbolExpert(nn.Module):
    def __init__(self, num_classes=43, pretrained=False, dropout=0.3):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = timm.create_model(
            'efficientnet_b0', pretrained=pretrained, num_classes=0, global_pool='avg')
        feature_dim = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


class SpecialistExpert(nn.Module):
    def __init__(self, num_classes=43, num_specialist_classes=16,
                 specialist_class_ids=None, pretrained=False, dropout=0.3):
        super().__init__()
        self.num_classes = num_classes
        self.num_specialist_classes = num_specialist_classes
        self.specialist_class_ids = specialist_class_ids or list(range(num_specialist_classes))
        self.backbone = timm.create_model(
            'efficientnet_b0', pretrained=pretrained, num_classes=0, global_pool='avg')
        feature_dim = self.backbone.num_features
        self.specialist_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_specialist_classes),
        )

    def forward(self, x):
        return self.specialist_head(self.backbone(x))

    def forward_full_space(self, x):
        specialist_logits = self.forward(x)
        batch_size = x.size(0)
        full_logits = torch.full(
            (batch_size, self.num_classes), -100.0, device=x.device)
        for spec_idx, cls_id in enumerate(self.specialist_class_ids):
            full_logits[:, cls_id] = specialist_logits[:, spec_idx]
        return full_logits


class DegradationAwareFusionMLP(nn.Module):
    def __init__(self, num_classes=43, num_degradation_features=7,
                 hidden_dims=None, gate_hidden=32, dropout=0.3):
        super().__init__()
        self.num_classes = num_classes
        self.num_degradation_features = num_degradation_features
        hidden_dims = hidden_dims or [256, 128, 64]

        self.gate = nn.Sequential(
            nn.Linear(num_degradation_features, gate_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(gate_hidden, 2),
            nn.Softmax(dim=1),
        )

        input_dim = num_classes * 2 + num_degradation_features
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.mlp = nn.Sequential(*layers)

    def forward(self, expert1_probs, expert2_probs, degradation_features):
        gate_weights = self.gate(degradation_features)
        w1 = gate_weights[:, 0:1]
        w2 = gate_weights[:, 1:2]
        gated_e1 = expert1_probs * w1
        gated_e2 = expert2_probs * w2
        x = torch.cat([gated_e1, gated_e2, degradation_features], dim=1)
        return self.mlp(x)


# ─────────────────────────────────────────────────────────────────────────────
# Load checkpoints
# ─────────────────────────────────────────────────────────────────────────────
def load_symbol_expert():
    print("[INFO] Loading SymbolExpert (Expert 1)...")
    model = SymbolExpert(num_classes=NUM_CLASSES, pretrained=False).to(DEVICE)
    path = CKPT_DIR / "symbol_expert_best.pth"
    try:
        ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"  Loaded from epoch {ckpt.get('epoch','?')}, val_acc={ckpt.get('val_acc','?'):.4f}")
    except Exception as e:
        print(f"  [ERROR] Failed to load symbol expert: {e}")
        raise
    model.eval()
    return model


def load_specialist_expert():
    print("[INFO] Loading SpecialistExpert (Expert 2)...")
    model = SpecialistExpert(
        num_classes=NUM_CLASSES,
        num_specialist_classes=NUM_SPECIALIST_CLASSES,
        specialist_class_ids=SPECIALIST_CLASS_IDS,
        pretrained=False,
    ).to(DEVICE)
    path = CKPT_DIR / "specialist_expert_best.pth"
    try:
        ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        print(f"  Loaded, val_acc={ckpt.get('val_acc','?'):.4f}")
        print(f"  Specialist classes: {ckpt.get('specialist_classes', SPECIALIST_CLASS_IDS)}")
    except Exception as e:
        print(f"  [ERROR] Failed to load specialist expert: {e}")
        raise
    model.eval()
    return model


def load_fusion_model():
    print("[INFO] Loading DegradationAwareFusionMLP...")
    model = DegradationAwareFusionMLP(
        num_classes=NUM_CLASSES,
        num_degradation_features=7,
        hidden_dims=[256, 128, 64],
        gate_hidden=32,
    ).to(DEVICE)

    # Try primary checkpoint first, then fallback
    for fname in ["fusion_degradation_aware_best.pth", "fusion_degradation_aware_mlp_best.pth"]:
        path = CKPT_DIR / fname
        if path.exists():
            try:
                state_dict = torch.load(path, map_location=DEVICE, weights_only=False)
                # The checkpoint IS the state dict (no wrapper keys)
                model.load_state_dict(state_dict)
                print(f"  Loaded from {fname}")
                break
            except Exception as e:
                print(f"  [WARN] Failed to load {fname}: {e}")
    else:
        raise RuntimeError("No fusion checkpoint found!")

    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Degradation feature extraction (matches src/utils/degradation_features.py)
# ─────────────────────────────────────────────────────────────────────────────
def extract_degradation_features_single(image_rgb_uint8: np.ndarray, target_size=48) -> np.ndarray:
    """Extract 7-dim degradation feature vector from RGB uint8 image."""
    img = image_rgb_uint8
    if img.shape[:2] != (target_size, target_size):
        img = cv2.resize(img, (target_size, target_size))

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # 1. variance_of_laplacian
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    var_lap = float(lap.var())

    # 2. mean_brightness
    mean_bright = float(gray.mean() / 255.0)

    # 3. contrast_std
    contrast = float(gray.std() / 128.0)

    # 4. shannon_entropy
    hist = np.bincount(gray.flatten(), minlength=256).astype(float)
    hist = hist / (hist.sum() + 1e-10)
    ent = -np.sum(hist * np.log2(hist + 1e-10))
    entropy = float(ent / 8.0)

    # 5. edge_density
    edges = cv2.Canny(gray, 50, 150)
    edge_dens = float(edges.sum() / 255.0 / (gray.shape[0] * gray.shape[1]))

    # 6. saturation
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    saturation = float(hsv[:, :, 1].astype(float).mean() / 255.0)

    # 7. noise_estimate
    median_f = cv2.medianBlur(gray, 3)
    diff = np.abs(gray.astype(float) - median_f.astype(float))
    noise = float(diff.mean() / 128.0)

    return np.array([var_lap, mean_bright, contrast, entropy, edge_dens, saturation, noise],
                    dtype=np.float32)


def normalize_deg_features(features_batch: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Z-score normalize using precomputed stats."""
    return (features_batch - mean) / (std + 1e-8)


# ─────────────────────────────────────────────────────────────────────────────
# Image preprocessing
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_image(img_rgb: np.ndarray) -> torch.Tensor:
    """Resize to 48x48, normalize to GTSRB stats, return CHW float tensor."""
    img = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img_f = img.astype(np.float32) / 255.0
    mean = np.array(GTSRB_MEAN, dtype=np.float32)
    std  = np.array(GTSRB_STD,  dtype=np.float32)
    img_f = (img_f - mean) / std
    # HWC -> CHW
    return torch.from_numpy(img_f.transpose(2, 0, 1))


# ─────────────────────────────────────────────────────────────────────────────
# Load GT labels
# ─────────────────────────────────────────────────────────────────────────────
def load_gt_labels() -> dict:
    """Load {stem: class_id} from GT-final_test.csv."""
    labels = {}
    with open(GT_CSV_PATH) as f:
        reader = csv.DictReader(f, delimiter=';')
        for row in reader:
            stem = Path(row['Filename']).stem
            labels[stem] = int(row['ClassId'])
    print(f"[INFO] Loaded {len(labels)} GT labels from {GT_CSV_PATH}")
    return labels


# ─────────────────────────────────────────────────────────────────────────────
# Run inference on a single corruption/severity combo
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def run_inference_on_corruption(
    corruption_type: str,
    severity: int,
    gt_labels: dict,
    expert1: nn.Module,
    expert2: nn.Module,
    fusion: nn.Module,
    deg_mean: np.ndarray,
    deg_std: np.ndarray,
):
    """
    Returns (expert1_acc, fusion_acc) for this corruption/severity.
    Images are loaded from disk at data/processed/corruption_benchmark/.
    """
    img_dir = CORRUPTION_DIR / corruption_type / f"severity_{severity}"
    if not img_dir.exists():
        print(f"  [ERROR] Missing dir: {img_dir}")
        return 0.0, 0.0

    # Collect all image paths that have GT labels
    samples = []
    for img_path in sorted(img_dir.glob("*.png")):
        stem = img_path.stem
        if stem in gt_labels:
            samples.append((img_path, gt_labels[stem]))

    if len(samples) == 0:
        print(f"  [WARN] No matching GT labels found for {corruption_type}/severity_{severity}")
        return 0.0, 0.0

    expert1_correct = 0
    fusion_correct = 0
    total = 0

    # Process in batches
    for batch_start in range(0, len(samples), BATCH_SIZE):
        batch = samples[batch_start: batch_start + BATCH_SIZE]

        imgs_tensors = []
        deg_feats_list = []
        labels_list = []

        for img_path, label in batch:
            try:
                img_rgb = np.array(Image.open(img_path).convert('RGB'))
            except Exception as e:
                print(f"    [WARN] Could not load {img_path}: {e}")
                continue

            # Preprocessed tensor for model
            imgs_tensors.append(preprocess_image(img_rgb))

            # Raw features for degradation (on original corrupted image, not normalized tensor)
            deg_feat = extract_degradation_features_single(img_rgb)
            deg_feats_list.append(deg_feat)

            labels_list.append(label)

        if len(imgs_tensors) == 0:
            continue

        imgs_batch = torch.stack(imgs_tensors).to(DEVICE)          # (B, 3, 48, 48)
        labels_t = torch.tensor(labels_list, dtype=torch.long).to(DEVICE)

        # Normalize degradation features
        deg_arr = np.stack(deg_feats_list)                         # (B, 7)
        deg_arr_norm = normalize_deg_features(deg_arr, deg_mean, deg_std)
        deg_tensor = torch.tensor(deg_arr_norm, dtype=torch.float32).to(DEVICE)

        # ── Expert 1 inference ──────────────────────────────────────────────
        e1_logits = expert1(imgs_batch)                            # (B, 43)
        e1_preds = e1_logits.argmax(dim=1)
        expert1_correct += (e1_preds == labels_t).sum().item()

        # ── Full Fusion inference ────────────────────────────────────────────
        e1_probs = F.softmax(e1_logits, dim=1)                     # (B, 43)
        e2_full_logits = expert2.forward_full_space(imgs_batch)    # (B, 43)
        e2_probs = F.softmax(e2_full_logits, dim=1)                # (B, 43)

        # Fusion MLP → logits → temperature scale → softmax → argmax
        fused_logits = fusion(e1_probs, e2_probs, deg_tensor)      # (B, 43)
        fused_logits_scaled = fused_logits / TEMPERATURE
        fusion_preds = fused_logits_scaled.argmax(dim=1)
        fusion_correct += (fusion_preds == labels_t).sum().item()

        total += len(labels_list)

    expert1_acc = expert1_correct / total if total > 0 else 0.0
    fusion_acc  = fusion_correct / total  if total > 0 else 0.0

    return expert1_acc, fusion_acc


# ─────────────────────────────────────────────────────────────────────────────
# Main experiment
# ─────────────────────────────────────────────────────────────────────────────
def run_experiment():
    # Load models
    expert1  = load_symbol_expert()
    expert2  = load_specialist_expert()
    fusion   = load_fusion_model()

    # Load degradation feature normalization stats
    deg_mean = np.load(CKPT_DIR / "fusion_features" / "deg_feat_mean.npy")
    deg_std  = np.load(CKPT_DIR / "fusion_features" / "deg_feat_std.npy")
    print(f"[INFO] Loaded deg_feat normalization stats: mean shape={deg_mean.shape}")

    # Load GT labels
    gt_labels = load_gt_labels()

    # Run inference for every corruption × severity
    results = []  # list of dicts

    print("\n[INFO] Running inference across all corruptions and severities...")
    print(f"       Corruptions: {CORRUPTIONS}")
    print(f"       Severities:  {SEVERITIES}")
    print()

    for corruption in CORRUPTIONS:
        for severity in SEVERITIES:
            print(f"  {corruption} | severity {severity} ...", end=" ", flush=True)
            e1_acc, fus_acc = run_inference_on_corruption(
                corruption, severity, gt_labels,
                expert1, expert2, fusion,
                deg_mean, deg_std,
            )
            results.append({
                "corruption":  corruption,
                "severity":    severity,
                "expert1_acc": e1_acc,
                "fusion_acc":  fus_acc,
            })
            print(f"Expert1={e1_acc:.4f}  Fusion={fus_acc:.4f}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Save CSV
# ─────────────────────────────────────────────────────────────────────────────
def save_csv(results):
    out_path = TABLE_DIR / "corruption_comparison.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["corruption", "severity", "expert1_acc", "fusion_acc"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[INFO] Saved CSV: {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Build accuracy arrays for plotting
# ─────────────────────────────────────────────────────────────────────────────
def build_accuracy_arrays(results):
    """
    Returns:
        e1_arr:  (num_corruptions, 3) array of Expert 1 accs
        fus_arr: (num_corruptions, 3) array of Fusion accs
    """
    e1_arr  = np.zeros((len(CORRUPTIONS), len(SEVERITIES)))
    fus_arr = np.zeros((len(CORRUPTIONS), len(SEVERITIES)))
    for row in results:
        ci = CORRUPTIONS.index(row["corruption"])
        si = SEVERITIES.index(row["severity"])
        e1_arr[ci, si]  = row["expert1_acc"]
        fus_arr[ci, si] = row["fusion_acc"]
    return e1_arr, fus_arr


# ─────────────────────────────────────────────────────────────────────────────
# Generate heatmap figure
# ─────────────────────────────────────────────────────────────────────────────
def plot_heatmap(e1_arr, fus_arr):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns

    corruption_labels = [c.replace("_", "\n") for c in CORRUPTIONS]
    severity_labels   = ["S1", "S2", "S3"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Accuracy Under Corruption: Expert 1 vs Fusion System", fontsize=14, fontweight='bold')

    for ax, data, title in zip(
        axes,
        [e1_arr, fus_arr],
        ["Expert 1 (EfficientNet-B0)", "Fusion System (Proposed)"],
    ):
        sns.heatmap(
            data,
            ax=ax,
            annot=True,
            fmt=".3f",
            vmin=0.0,
            vmax=1.0,
            cmap="RdYlGn",
            xticklabels=severity_labels,
            yticklabels=corruption_labels,
            linewidths=0.5,
            cbar_kws={"label": "Accuracy"},
        )
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Severity", fontsize=11)
        ax.set_ylabel("Corruption Type", fontsize=11)
        ax.tick_params(axis='y', labelsize=9)

    plt.tight_layout()
    out_path = FIGURE_DIR / "corruption_comparison_heatmap.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Saved heatmap: {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Generate bar chart figure
# ─────────────────────────────────────────────────────────────────────────────
def plot_bar_chart(e1_arr, fus_arr):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Average over severities
    e1_avg  = e1_arr.mean(axis=1)
    fus_avg = fus_arr.mean(axis=1)

    x = np.arange(len(CORRUPTIONS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, e1_avg,  width, label='Expert 1 (EfficientNet-B0)', color='steelblue',   alpha=0.85)
    bars2 = ax.bar(x + width/2, fus_avg, width, label='Fusion System (Proposed)',   color='darkorange', alpha=0.85)

    # Value labels on bars
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., h + 0.005,
                f'{h:.3f}', ha='center', va='bottom', fontsize=8, color='steelblue')
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., h + 0.005,
                f'{h:.3f}', ha='center', va='bottom', fontsize=8, color='darkorange')

    ax.set_title("Average Accuracy by Corruption Type: Expert 1 vs Fusion", fontsize=13, fontweight='bold')
    ax.set_xlabel("Corruption Type", fontsize=11)
    ax.set_ylabel("Accuracy (avg over severities 1–3)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in CORRUPTIONS], fontsize=9)
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    out_path = FIGURE_DIR / "fusion_vs_expert_bar.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Saved bar chart: {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Generate LaTeX table
# ─────────────────────────────────────────────────────────────────────────────
def generate_latex_table(e1_arr, fus_arr):
    """Print LaTeX table to stdout and return as string."""

    def fmt(v):
        return f"{v:.3f}"

    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"\centering")
    lines.append(r"\caption{Accuracy Under Synthetic Corruptions: Expert~1 vs. Proposed Fusion System}")
    lines.append(r"\label{tab:corruption_comparison}")
    lines.append(r"\begin{tabular}{lcccccccc}")
    lines.append(r"\hline")
    lines.append(r" & \multicolumn{4}{c}{Expert 1 (EfficientNet-B0)} & \multicolumn{4}{c}{Fusion System (Proposed)} \\")
    lines.append(r"Corruption & S1 & S2 & S3 & Avg & S1 & S2 & S3 & Avg \\")
    lines.append(r"\hline")

    for ci, corruption in enumerate(CORRUPTIONS):
        nice = corruption.replace("_", " ").title()
        e1_s1, e1_s2, e1_s3 = e1_arr[ci, 0], e1_arr[ci, 1], e1_arr[ci, 2]
        e1_avg = e1_arr[ci].mean()
        fu_s1, fu_s2, fu_s3 = fus_arr[ci, 0], fus_arr[ci, 1], fus_arr[ci, 2]
        fu_avg = fus_arr[ci].mean()
        row = (f"{nice} & {fmt(e1_s1)} & {fmt(e1_s2)} & {fmt(e1_s3)} & {fmt(e1_avg)} & "
               f"{fmt(fu_s1)} & {fmt(fu_s2)} & {fmt(fu_s3)} & {fmt(fu_avg)} \\\\")
        lines.append(row)

    lines.append(r"\hline")
    # Mean row
    e1_mean_vals = e1_arr.mean(axis=0)
    fu_mean_vals = fus_arr.mean(axis=0)
    e1_grand = e1_arr.mean()
    fu_grand = fus_arr.mean()
    mean_row = (r"\textbf{Mean} & "
                f"{fmt(e1_mean_vals[0])} & {fmt(e1_mean_vals[1])} & {fmt(e1_mean_vals[2])} & {fmt(e1_grand)} & "
                f"{fmt(fu_mean_vals[0])} & {fmt(fu_mean_vals[1])} & {fmt(fu_mean_vals[2])} & {fmt(fu_grand)} \\\\")
    lines.append(mean_row)
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    table_str = "\n".join(lines)
    print("\n" + "=" * 70)
    print("LaTeX Table:")
    print("=" * 70)
    print(table_str)
    print("=" * 70 + "\n")
    return table_str


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 70)
    print("Corruption Robustness Comparison: Expert 1 vs Fusion System")
    print("=" * 70)

    results = run_experiment()

    # Save CSV
    csv_path = save_csv(results)

    # Build arrays
    e1_arr, fus_arr = build_accuracy_arrays(results)

    # Figures
    plot_heatmap(e1_arr, fus_arr)
    plot_bar_chart(e1_arr, fus_arr)

    # LaTeX table
    latex_str = generate_latex_table(e1_arr, fus_arr)

    # Summary statistics
    print("\n" + "=" * 70)
    print("Summary Statistics")
    print("=" * 70)
    print(f"  Expert 1  overall mean accuracy: {e1_arr.mean():.4f}")
    print(f"  Fusion    overall mean accuracy: {fus_arr.mean():.4f}")
    print(f"  Delta (Fusion - Expert1):        {(fus_arr.mean() - e1_arr.mean()):+.4f}")
    print()
    print("  Per-corruption averages:")
    for ci, corr in enumerate(CORRUPTIONS):
        print(f"    {corr:20s}: Expert1={e1_arr[ci].mean():.4f}  Fusion={fus_arr[ci].mean():.4f}  "
              f"delta={fus_arr[ci].mean()-e1_arr[ci].mean():+.4f}")

    print("\n[DONE] All outputs saved.")
    print(f"  CSV:              {TABLE_DIR / 'corruption_comparison.csv'}")
    print(f"  Heatmap figure:   {FIGURE_DIR / 'corruption_comparison_heatmap.png'}")
    print(f"  Bar chart figure: {FIGURE_DIR / 'fusion_vs_expert_bar.png'}")
