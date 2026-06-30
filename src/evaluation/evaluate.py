#!/usr/bin/env python3
"""
Full evaluation suite for all models and conditions.
Generates tables, figures, and summary reports.
"""

import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from sklearn.metrics import (
    confusion_matrix, classification_report, f1_score,
    accuracy_score
)

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.experts.symbol_expert.model import SymbolExpert
from src.experts.specialist_expert.model import SpecialistExpert
from src.fusion.models import LearnedFusionMLP, DegradationAwareFusionMLP
from src.common.dataset import GTSRBDataset, CorruptedGTSRBDataset, get_class_names
from src.utils.degradation_features import extract_from_tensor

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_DIR = Path("/home/fortwolf/projects/img_proj/outputs/checkpoints")
FIG_DIR = Path("/home/fortwolf/projects/img_proj/outputs/figures")
TABLE_DIR = Path("/home/fortwolf/projects/img_proj/outputs/tables")
REPORT_DIR = Path("/home/fortwolf/projects/img_proj/outputs/reports")
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = get_class_names()
NUM_CLASSES = 43
IMG_SIZE = 48
BATCH_SIZE = 256
SPECIALIST_CLASSES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 32, 41, 42]
CORRUPTION_TYPES = ["gaussian_blur", "motion_blur", "gaussian_noise", "brightness", "contrast", "haze", "jpeg_artifact"]
SEVERITIES = [1, 2, 3]


def load_symbol_expert():
    model = SymbolExpert(num_classes=NUM_CLASSES, pretrained=False).to(DEVICE)
    ckpt = torch.load(CKPT_DIR / "symbol_expert_best.pth", map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model


def load_specialist_expert():
    model = SpecialistExpert(
        num_classes=NUM_CLASSES, num_specialist_classes=len(SPECIALIST_CLASSES),
        specialist_class_ids=SPECIALIST_CLASSES, pretrained=False
    ).to(DEVICE)
    ckpt = torch.load(CKPT_DIR / "specialist_expert_best.pth", map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model


def load_fusion_model():
    model = DegradationAwareFusionMLP(num_classes=NUM_CLASSES, num_degradation_features=7).to(DEVICE)
    ckpt_path = CKPT_DIR / "fusion_degradation_aware_mlp_best.pth"
    if not ckpt_path.exists():
        ckpt_path = CKPT_DIR / "fusion_degradation_aware_best.pth"
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=False))
    model.eval()
    return model


@torch.no_grad()
def evaluate_model_on_loader(model, loader, model_type="symbol"):
    all_preds = []
    all_labels = []
    all_confs = []

    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        with autocast():
            if model_type == "specialist_full":
                logits = model.forward_full_space(imgs)
            else:
                logits = model(imgs)
        probs = F.softmax(logits, dim=1)
        confs, preds = probs.max(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_confs.extend(confs.cpu().numpy())

    return np.array(all_preds), np.array(all_labels), np.array(all_confs)


def plot_confusion_matrix(labels, preds, top_n=20, title="Confusion Matrix", save_path=None):
    """Plot confusion matrix for top-n most common classes."""
    cm = confusion_matrix(labels, preds)
    # Normalize
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)

    # Select classes with most errors
    diag = np.diag(cm_norm)
    error_classes = np.argsort(diag)[:top_n]
    sel = sorted(error_classes)

    cm_sel = cm_norm[np.ix_(sel, sel)]
    names = [CLASS_NAMES.get(i, str(i))[:15] for i in sel]

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm_sel, cmap='Blues', aspect='auto', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(sel)))
    ax.set_yticks(range(len(sel)))
    ax.set_xticklabels(names, rotation=90, fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)

    # Annotate
    for i in range(len(sel)):
        for j in range(len(sel)):
            val = cm_sel[i, j]
            if val > 0.05:
                ax.text(j, i, f"{val:.2f}", ha='center', va='center', fontsize=6,
                        color='white' if val > 0.5 else 'black')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_path}")
    return fig


def generate_degradation_heatmap(results_by_corruption: dict, save_path: Path):
    """Generate heatmap of accuracy vs corruption type and severity."""
    corruptions = list(results_by_corruption.keys())
    severities = SEVERITIES

    data = np.zeros((len(corruptions), len(severities)))
    for i, corr in enumerate(corruptions):
        for j, sev in enumerate(severities):
            data[i, j] = results_by_corruption[corr].get(sev, 0.0)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=0.7, vmax=1.0)
    plt.colorbar(im, ax=ax, label='Accuracy')
    ax.set_xticks(range(len(severities)))
    ax.set_yticks(range(len(corruptions)))
    ax.set_xticklabels([f"Severity {s}" for s in severities])
    ax.set_yticklabels([c.replace('_', ' ').title() for c in corruptions], fontsize=10)
    ax.set_title("Symbol Expert: Accuracy by Corruption Type and Severity", fontsize=12)
    ax.set_xlabel("Corruption Severity")

    for i in range(len(corruptions)):
        for j in range(len(severities)):
            ax.text(j, i, f"{data[i,j]:.3f}", ha='center', va='center',
                    fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def main():
    print("=" * 60)
    print("Full Evaluation Suite")
    print("=" * 60)

    results = {}

    # Load models
    print("\nLoading models...")
    symbol_model = load_symbol_expert()
    specialist_model = load_specialist_expert()
    fusion_model = load_fusion_model()

    # 1. Clean test set evaluation
    print("\n1. Clean test set evaluation...")
    test_dataset = GTSRBDataset(split="test", img_size=IMG_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    sym_preds, sym_labels, sym_confs = evaluate_model_on_loader(symbol_model, test_loader, "symbol")
    sym_acc = accuracy_score(sym_labels, sym_preds)
    sym_f1 = f1_score(sym_labels, sym_preds, average='macro')
    print(f"  Symbol Expert - Acc: {sym_acc:.4f}, Macro F1: {sym_f1:.4f}")

    spec_preds, spec_labels, spec_confs = evaluate_model_on_loader(specialist_model, test_loader, "specialist_full")
    spec_acc = accuracy_score(spec_labels, spec_preds)
    spec_f1 = f1_score(spec_labels, spec_preds, average='macro', zero_division=0)
    print(f"  Specialist Expert (full space) - Acc: {spec_acc:.4f}, Macro F1: {spec_f1:.4f}")

    results["clean_test"] = {
        "symbol_expert": {"acc": sym_acc, "macro_f1": sym_f1},
        "specialist_expert": {"acc": spec_acc, "macro_f1": spec_f1},
    }

    # Fusion on clean test
    feat_dir = CKPT_DIR / "fusion_features"
    if (feat_dir / "labels_test.npy").exists():
        e1_logits = np.load(feat_dir / "expert1_test_logits.npy")
        e2_logits = np.load(feat_dir / "expert2_test_logits.npy")
        deg_feats = np.load(feat_dir / "degradation_test_features.npy")
        test_lbl = np.load(feat_dir / "labels_test.npy")
        deg_mean = np.load(feat_dir / "deg_feat_mean.npy") if (feat_dir / "deg_feat_mean.npy").exists() else np.zeros(7)
        deg_std = np.load(feat_dir / "deg_feat_std.npy") if (feat_dir / "deg_feat_std.npy").exists() else np.ones(7)
        deg_feats_norm = (deg_feats - deg_mean) / (deg_std + 1e-8)

        e1_t = torch.tensor(e1_logits, dtype=torch.float32).to(DEVICE)
        e2_t = torch.tensor(e2_logits, dtype=torch.float32).to(DEVICE)
        deg_t = torch.tensor(deg_feats_norm, dtype=torch.float32).to(DEVICE)
        lbl_t = torch.tensor(test_lbl, dtype=torch.long).to(DEVICE)

        with torch.no_grad():
            e1_prob = F.softmax(e1_t, dim=1)
            e2_prob = F.softmax(e2_t, dim=1)
            fusion_logits = fusion_model(e1_prob, e2_prob, deg_t)
        fusion_preds = fusion_logits.argmax(dim=1).cpu().numpy()
        fusion_labels = test_lbl
        fusion_acc = accuracy_score(fusion_labels, fusion_preds)
        fusion_f1 = f1_score(fusion_labels, fusion_preds, average='macro')
        print(f"  Fusion (degradation-aware) - Acc: {fusion_acc:.4f}, Macro F1: {fusion_f1:.4f}")
        results["clean_test"]["fusion_degradation_aware"] = {"acc": fusion_acc, "macro_f1": fusion_f1}

    # 2. Confusion matrix
    print("\n2. Generating confusion matrix...")
    plot_confusion_matrix(
        sym_labels, sym_preds,
        top_n=20,
        title="Symbol Expert Confusion Matrix (Worst-performing Classes)",
        save_path=FIG_DIR / "confusion_matrix.png"
    )

    # 3. Per-class results for specialist classes
    print("\n3. Specialist class comparison...")
    spec_class_results = []
    for cls_id in SPECIALIST_CLASSES:
        mask = sym_labels == cls_id
        if mask.sum() == 0:
            continue
        sym_cls_acc = accuracy_score(sym_labels[mask], sym_preds[mask])
        spec_mask = spec_labels == cls_id
        if spec_mask.sum() == 0:
            continue
        spec_cls_acc = accuracy_score(spec_labels[spec_mask], spec_preds[spec_mask])
        spec_class_results.append({
            "class_id": cls_id,
            "class_name": CLASS_NAMES.get(cls_id, str(cls_id))[:30],
            "count": int(mask.sum()),
            "symbol_acc": sym_cls_acc,
            "specialist_acc": spec_cls_acc,
            "specialist_advantage": spec_cls_acc - sym_cls_acc
        })

    df_spec = pd.DataFrame(spec_class_results)
    df_spec.to_csv(TABLE_DIR / "specialist_comparison.csv", index=False)
    print(df_spec[["class_id", "class_name", "symbol_acc", "specialist_acc", "specialist_advantage"]].to_string())

    # 4. Degradation robustness evaluation
    print("\n4. Degradation robustness evaluation...")
    degradation_results = {}

    for corruption in CORRUPTION_TYPES:
        degradation_results[corruption] = {}
        for severity in SEVERITIES:
            try:
                corr_dataset = CorruptedGTSRBDataset(corruption, severity, img_size=IMG_SIZE)
                if len(corr_dataset) == 0:
                    continue
                corr_loader = DataLoader(corr_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
                preds, labels, _ = evaluate_model_on_loader(symbol_model, corr_loader)
                acc = accuracy_score(labels, preds)
                degradation_results[corruption][severity] = acc
                print(f"  {corruption} s{severity}: {acc:.4f}")
            except Exception as e:
                print(f"  [WARN] {corruption} s{severity}: {e}")

    # Degradation heatmap
    if degradation_results:
        generate_degradation_heatmap(degradation_results, FIG_DIR / "degradation_heatmap.png")

        # Save degradation results table
        rows = []
        for corr, sev_dict in degradation_results.items():
            for sev, acc in sev_dict.items():
                rows.append({
                    "corruption": corr,
                    "severity": sev,
                    "symbol_expert_acc": acc
                })
        df_deg = pd.DataFrame(rows)
        df_deg.to_csv(TABLE_DIR / "degradation_results.csv", index=False)

    # 5. Fusion ablation table (from precomputed results)
    ablation_path = TABLE_DIR / "ablation_results.csv"
    if ablation_path.exists():
        df_abl = pd.read_csv(ablation_path)
        print(f"\n5. Fusion Ablation Results:")
        print(df_abl.to_string(index=False))

    # 6. Main results summary table
    print("\n6. Generating main results table...")
    main_results = []
    for model_name, metrics in results.get("clean_test", {}).items():
        main_results.append({
            "model": model_name,
            "test_accuracy": f"{metrics['acc']:.4f}",
            "macro_f1": f"{metrics.get('macro_f1', 0):.4f}",
            "condition": "clean"
        })

    # Add corruption averages
    for corr, sev_dict in degradation_results.items():
        if sev_dict:
            avg_acc = np.mean(list(sev_dict.values()))
            main_results.append({
                "model": "symbol_expert",
                "test_accuracy": f"{avg_acc:.4f}",
                "macro_f1": "N/A",
                "condition": f"avg_{corr}"
            })

    df_main = pd.DataFrame(main_results)
    df_main.to_csv(TABLE_DIR / "main_results.csv", index=False)
    print(df_main.to_string(index=False))

    # 7. Save final results JSON
    final_summary = {
        "clean_test_results": results.get("clean_test", {}),
        "degradation_by_corruption": {
            corr: {str(sev): acc for sev, acc in sev_dict.items()}
            for corr, sev_dict in degradation_results.items()
        },
        "symbol_expert_file": str(CKPT_DIR / "symbol_expert_best.pth"),
        "specialist_expert_file": str(CKPT_DIR / "specialist_expert_best.pth"),
        "fusion_file": str(CKPT_DIR / "fusion_degradation_aware_mlp_best.pth"),
    }
    with open(REPORT_DIR / "final_results_summary.json", 'w') as f:
        json.dump(final_summary, f, indent=2, default=str)

    # Save text summary
    with open(REPORT_DIR / "final_results_summary.md", 'w') as f:
        f.write("# Final Results Summary\n\n")
        f.write("## Clean Test Set Performance\n\n")
        f.write("| Model | Accuracy | Macro F1 |\n")
        f.write("|-------|----------|----------|\n")
        for name, m in results.get("clean_test", {}).items():
            f.write(f"| {name} | {m['acc']:.4f} | {m.get('macro_f1', 0):.4f} |\n")

        f.write("\n## Degradation Robustness (Symbol Expert)\n\n")
        f.write("| Corruption | Severity 1 | Severity 2 | Severity 3 |\n")
        f.write("|------------|------------|------------|------------|\n")
        for corr, sev_dict in degradation_results.items():
            s1 = sev_dict.get(1, "N/A")
            s2 = sev_dict.get(2, "N/A")
            s3 = sev_dict.get(3, "N/A")
            s1s = f"{s1:.4f}" if isinstance(s1, float) else "N/A"
            s2s = f"{s2:.4f}" if isinstance(s2, float) else "N/A"
            s3s = f"{s3:.4f}" if isinstance(s3, float) else "N/A"
            f.write(f"| {corr} | {s1s} | {s2s} | {s3s} |\n")

    print(f"\n[DONE] Evaluation complete.")
    print(f"Figures: {FIG_DIR}")
    print(f"Tables: {TABLE_DIR}")
    print(f"Reports: {REPORT_DIR}")
    return final_summary


if __name__ == "__main__":
    main()
