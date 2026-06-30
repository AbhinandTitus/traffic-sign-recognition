#!/usr/bin/env python3
"""
Temperature scaling calibration and reliability evaluation.
"""

import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.experts.symbol_expert.model import SymbolExpert
from src.common.dataset import GTSRBDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_DIR = Path("/home/fortwolf/projects/img_proj/outputs/checkpoints")
FIG_DIR = Path("/home/fortwolf/projects/img_proj/outputs/figures")
TABLE_DIR = Path("/home/fortwolf/projects/img_proj/outputs/tables")
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

NUM_BINS = 15


class TemperatureScaling(nn.Module):
    """Temperature scaling wrapper around a model."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, x):
        logits = self.model(x)
        return logits / self.temperature

    def set_temperature(self, val: float):
        self.temperature.data.fill_(val)


def compute_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """
    Expected Calibration Error (ECE).
    Measures alignment between predicted confidence and actual accuracy.
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(confidences)

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        bin_acc = correct[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += mask.sum() / n * abs(bin_acc - bin_conf)

    return float(ece)


@torch.no_grad()
def get_confidences_and_labels(model, loader):
    """Run model on dataset and collect softmax confidences and labels."""
    model.eval()
    all_confs = []
    all_correct = []
    all_logits = []

    for imgs, labels in tqdm(loader, desc="Collecting predictions"):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        with autocast():
            logits = model(imgs)
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        correct = (pred == labels).float()

        all_confs.append(conf.cpu().numpy())
        all_correct.append(correct.cpu().numpy())
        all_logits.append(logits.cpu().float().numpy())

    return (
        np.concatenate(all_confs),
        np.concatenate(all_correct),
        np.concatenate(all_logits),
    )


def calibrate_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """
    Find optimal temperature on validation set using NLL loss.
    """
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.long)

    temperature = nn.Parameter(torch.ones(1) * 1.5)
    optimizer = optim.LBFGS([temperature], lr=0.01, max_iter=50)
    criterion = nn.CrossEntropyLoss()

    def eval_fn():
        optimizer.zero_grad()
        scaled = logits_t / temperature
        loss = criterion(scaled, labels_t)
        loss.backward()
        return loss

    optimizer.step(eval_fn)
    return float(temperature.item())


def plot_reliability_diagram(
    confidences: np.ndarray,
    correct: np.ndarray,
    title: str,
    save_path: Path,
    n_bins: int = 15,
    ece: float = None,
):
    """Plot reliability diagram (calibration curve)."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_accs = []
    bin_confs = []
    bin_counts = []

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            bin_accs.append(0)
            bin_confs.append((lo + hi) / 2)
            bin_counts.append(0)
        else:
            bin_accs.append(correct[mask].mean())
            bin_confs.append(confidences[mask].mean())
            bin_counts.append(mask.sum())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Reliability diagram
    ax = axes[0]
    bin_centers = [(bin_boundaries[i] + bin_boundaries[i+1]) / 2 for i in range(n_bins)]
    bar_width = 1.0 / n_bins * 0.9
    bars = ax.bar(bin_centers, bin_accs, width=bar_width, alpha=0.7, color='steelblue', label='Accuracy')
    ax.plot([0, 1], [0, 1], 'r--', label='Perfect calibration')
    ax.set_xlabel('Confidence', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    title_str = title
    if ece is not None:
        title_str += f' (ECE={ece:.4f})'
    ax.set_title(title_str, fontsize=13)
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # Confidence histogram
    ax2 = axes[1]
    ax2.bar(bin_centers, bin_counts, width=bar_width, alpha=0.7, color='orange')
    ax2.set_xlabel('Confidence', fontsize=12)
    ax2.set_ylabel('Count', fontsize=12)
    ax2.set_title('Confidence Distribution', fontsize=13)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_risk_coverage_curve(
    confidences: np.ndarray,
    correct: np.ndarray,
    save_path: Path,
    abstain_threshold: float = None,
):
    """
    Plot risk-coverage curve.
    x-axis: coverage (fraction of predictions not abstained)
    y-axis: risk (error rate among non-abstained predictions)
    """
    thresholds = np.linspace(0, 1, 100)
    coverages = []
    risks = []

    for t in thresholds:
        mask = confidences >= t
        if mask.sum() == 0:
            coverages.append(0)
            risks.append(0)
        else:
            coverage = mask.sum() / len(confidences)
            risk = 1.0 - correct[mask].mean()
            coverages.append(coverage)
            risks.append(risk)

    # Area under risk-coverage curve
    aurc = np.trapz(risks[::-1], coverages[::-1])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(coverages, risks, 'b-', linewidth=2, label=f'Risk-Coverage (AURC={aurc:.4f})')
    ax.fill_between(coverages, risks, alpha=0.1)

    if abstain_threshold is not None:
        mask_thresh = confidences >= abstain_threshold
        if mask_thresh.sum() > 0:
            cov_at_thresh = mask_thresh.sum() / len(confidences)
            risk_at_thresh = 1.0 - correct[mask_thresh].mean()
            ax.axvline(cov_at_thresh, color='red', linestyle='--',
                       label=f'Abstain thresh={abstain_threshold:.2f}')
            ax.axhline(risk_at_thresh, color='red', linestyle=':', alpha=0.5)

    ax.set_xlabel('Coverage', fontsize=12)
    ax.set_ylabel('Risk (Error Rate)', fontsize=12)
    ax.set_title('Risk-Coverage Curve', fontsize=14)
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")
    return aurc


def run_calibration():
    """Full calibration pipeline."""
    print("=" * 60)
    print("Temperature Scaling Calibration")
    print("=" * 60)

    done_marker = CKPT_DIR / ".calibration_done"
    if done_marker.exists():
        print("[SKIP] Calibration already done.")
        return

    # Load symbol expert
    model = SymbolExpert(num_classes=43, pretrained=False).to(DEVICE)
    ckpt_path = CKPT_DIR / "symbol_expert_best.pth"
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # Load val set for calibration
    from src.common.dataset import GTSRBDataset
    val_dataset = GTSRBDataset(split="val", img_size=48)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False, num_workers=4)
    test_dataset = GTSRBDataset(split="test", img_size=48)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=4)

    # Pre-calibration metrics on val
    print("\nCollecting pre-calibration predictions...")
    val_confs, val_correct, val_logits = get_confidences_and_labels(model, val_loader)
    val_labels = np.argmax(
        np.load(CKPT_DIR / "fusion_features/labels_val.npy")
        if (CKPT_DIR / "fusion_features/labels_val.npy").exists()
        else val_correct,  # fallback
        axis=0
    )

    # Collect val labels properly
    val_labels_list = []
    model.eval()
    with torch.no_grad():
        for _, labels in val_loader:
            val_labels_list.extend(labels.numpy())
    val_labels = np.array(val_labels_list)

    pre_ece = compute_ece(val_confs, val_correct)
    print(f"Pre-calibration ECE (val): {pre_ece:.4f}")
    print(f"Pre-calibration mean confidence: {val_confs.mean():.4f}")
    print(f"Pre-calibration accuracy: {val_correct.mean():.4f}")

    # Find optimal temperature
    print("\nOptimizing temperature...")
    opt_temp = calibrate_temperature(val_logits, val_labels)
    print(f"Optimal temperature: {opt_temp:.4f}")

    # Apply temperature
    class TempModel(nn.Module):
        def __init__(self, base, temp):
            super().__init__()
            self.base = base
            self.temp = temp
        def forward(self, x):
            return self.base(x) / self.temp

    temp_model = TempModel(model, opt_temp).to(DEVICE)

    # Post-calibration metrics on val
    post_val_confs, post_val_correct, _ = get_confidences_and_labels(temp_model, val_loader)
    post_ece = compute_ece(post_val_confs, post_val_correct)
    print(f"Post-calibration ECE (val): {post_ece:.4f}")

    # Test set evaluation
    print("\nEvaluating on test set...")
    pre_test_confs, pre_test_correct, _ = get_confidences_and_labels(model, test_loader)
    post_test_confs, post_test_correct, _ = get_confidences_and_labels(temp_model, test_loader)
    pre_test_ece = compute_ece(pre_test_confs, pre_test_correct)
    post_test_ece = compute_ece(post_test_confs, post_test_correct)
    print(f"Pre-calibration ECE (test):  {pre_test_ece:.4f}")
    print(f"Post-calibration ECE (test): {post_test_ece:.4f}")

    # Plots
    print("\nGenerating calibration plots...")
    plot_reliability_diagram(
        pre_test_confs, pre_test_correct,
        "Before Temperature Scaling",
        FIG_DIR / "reliability_diagram_before.png",
        ece=pre_test_ece
    )
    plot_reliability_diagram(
        post_test_confs, post_test_correct,
        "After Temperature Scaling",
        FIG_DIR / "reliability_diagram_after.png",
        ece=post_test_ece
    )
    plot_reliability_diagram(
        post_test_confs, post_test_correct,
        "After Temperature Scaling",
        FIG_DIR / "reliability_diagram.png",
        ece=post_test_ece
    )

    aurc = plot_risk_coverage_curve(
        post_test_confs, post_test_correct,
        FIG_DIR / "risk_coverage_curve.png",
        abstain_threshold=0.5
    )

    # Save calibration results
    results = {
        "optimal_temperature": opt_temp,
        "pre_calibration_ece_val": pre_ece,
        "post_calibration_ece_val": post_ece,
        "pre_calibration_ece_test": pre_test_ece,
        "post_calibration_ece_test": post_test_ece,
        "risk_coverage_aurc": aurc,
        "mean_confidence_pre": float(pre_test_confs.mean()),
        "mean_confidence_post": float(post_test_confs.mean()),
    }
    with open(CKPT_DIR / "calibration_results.json", 'w') as f:
        json.dump(results, f, indent=2)

    # Update demo config
    config_path = Path("/home/fortwolf/projects/img_proj/configs/demo.yaml")
    if config_path.exists():
        import yaml
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        cfg['temperature'] = opt_temp
        with open(config_path, 'w') as f:
            yaml.dump(cfg, f)

    print(f"\n[DONE] Calibration complete. Temperature={opt_temp:.4f}")
    print(f"ECE improvement: {pre_test_ece:.4f} -> {post_test_ece:.4f}")

    done_marker.touch()
    return results


if __name__ == "__main__":
    run_calibration()
