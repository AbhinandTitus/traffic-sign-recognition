#!/usr/bin/env python3
"""
Train all fusion variants and save ablation results.
Uses precomputed expert logits and degradation features.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.fusion.models import LearnedFusionMLP, DegradationAwareFusionMLP
from src.fusion.models import fuse_baseline_symbol, fuse_baseline_specialist, fuse_naive_avg

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_DIR = Path("/home/fortwolf/projects/img_proj/outputs/checkpoints")
TABLE_DIR = Path("/home/fortwolf/projects/img_proj/outputs/tables")
LOG_DIR = Path("/home/fortwolf/projects/img_proj/outputs/logs")
TABLE_DIR.mkdir(parents=True, exist_ok=True)

NUM_CLASSES = 43
BATCH_SIZE = 256
EPOCHS = 30
LR = 1e-3


class FusionDataset(Dataset):
    """Dataset of precomputed expert logits + degradation features."""

    def __init__(self, split: str = "val"):
        feat_dir = CKPT_DIR / "fusion_features"
        self.e1_logits = np.load(feat_dir / f"expert1_{split}_logits.npy")
        self.e2_logits = np.load(feat_dir / f"expert2_{split}_logits.npy")
        self.deg_feats = np.load(feat_dir / f"degradation_{split}_features.npy")
        self.labels = np.load(feat_dir / f"labels_{split}.npy")

        # Normalize degradation features
        if split == "train":
            self.deg_mean = self.deg_feats.mean(0)
            self.deg_std = self.deg_feats.std(0) + 1e-8
            np.save(feat_dir / "deg_feat_mean.npy", self.deg_mean)
            np.save(feat_dir / "deg_feat_std.npy", self.deg_std)
        else:
            mean_path = feat_dir / "deg_feat_mean.npy"
            std_path = feat_dir / "deg_feat_std.npy"
            if mean_path.exists():
                self.deg_mean = np.load(mean_path)
                self.deg_std = np.load(std_path)
            else:
                self.deg_mean = np.zeros(self.deg_feats.shape[1])
                self.deg_std = np.ones(self.deg_feats.shape[1])

        self.deg_feats = (self.deg_feats - self.deg_mean) / self.deg_std

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        e1 = torch.tensor(self.e1_logits[idx], dtype=torch.float32)
        e2 = torch.tensor(self.e2_logits[idx], dtype=torch.float32)
        deg = torch.tensor(self.deg_feats[idx], dtype=torch.float32)
        label = int(self.labels[idx])
        return e1, e2, deg, label


def train_fusion_model(model, train_loader, val_loader, model_name: str):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    scaler = GradScaler()
    best_val_acc = 0.0
    best_ckpt = CKPT_DIR / f"fusion_{model_name}_best.pth"

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for e1, e2, deg, labels in train_loader:
            e1, e2, deg, labels = e1.to(DEVICE), e2.to(DEVICE), deg.to(DEVICE), labels.to(DEVICE)
            e1_prob = torch.softmax(e1, dim=1)
            e2_prob = torch.softmax(e2, dim=1)

            optimizer.zero_grad()
            with autocast():
                if isinstance(model, DegradationAwareFusionMLP):
                    logits = model(e1_prob, e2_prob, deg)
                else:
                    logits = model(e1_prob, e2_prob, deg)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        # Eval
        val_acc = eval_fusion_model(model, val_loader)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_ckpt)

        if epoch % 10 == 0:
            print(f"  {model_name} epoch {epoch}/{EPOCHS}: val_acc={val_acc:.4f}")

    return best_val_acc, best_ckpt


@torch.no_grad()
def eval_fusion_model(model, loader):
    model.eval()
    correct = 0
    total = 0
    for e1, e2, deg, labels in loader:
        e1, e2, deg, labels = e1.to(DEVICE), e2.to(DEVICE), deg.to(DEVICE), labels.to(DEVICE)
        e1_prob = torch.softmax(e1, dim=1)
        e2_prob = torch.softmax(e2, dim=1)
        with autocast():
            if isinstance(model, DegradationAwareFusionMLP):
                logits = model(e1_prob, e2_prob, deg)
            else:
                logits = model(e1_prob, e2_prob, deg)
        preds = logits.argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total if total > 0 else 0.0


@torch.no_grad()
def eval_static_fusion(method_fn, loader):
    correct = 0
    total = 0
    for e1, e2, deg, labels in loader:
        e1, e2, labels = e1.to(DEVICE), e2.to(DEVICE), labels.to(DEVICE)
        logits = method_fn(e1, e2)
        preds = logits.argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total if total > 0 else 0.0


def main():
    print("=" * 60)
    print("Training Fusion Variants")
    print("=" * 60)

    feat_dir = CKPT_DIR / "fusion_features"
    if not feat_dir.exists() or not (feat_dir / "expert1_train_logits.npy").exists():
        print("[ERROR] Fusion features not found. Run extract_fusion_features.py first.")
        return

    train_dataset = FusionDataset("train")
    val_dataset = FusionDataset("val")
    test_dataset = FusionDataset("test")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=2)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    results = {}

    # 1. Baseline: symbol only
    print("\n1. Evaluating baseline_symbol_only...")
    acc = eval_static_fusion(fuse_baseline_symbol, test_loader)
    results["baseline_symbol_only"] = {"test_acc": acc}
    print(f"   Test acc: {acc:.4f}")

    # 2. Baseline: specialist only
    print("\n2. Evaluating baseline_specialist_only...")
    acc = eval_static_fusion(fuse_baseline_specialist, test_loader)
    results["baseline_specialist_only"] = {"test_acc": acc}
    print(f"   Test acc: {acc:.4f}")

    # 3. Naive average
    print("\n3. Evaluating naive_avg...")
    acc = eval_static_fusion(fuse_naive_avg, test_loader)
    results["naive_avg"] = {"test_acc": acc}
    print(f"   Test acc: {acc:.4f}")

    # 4. Learned MLP (no degradation)
    print("\n4. Training learned_mlp...")
    learned_mlp = LearnedFusionMLP(
        num_classes=NUM_CLASSES, use_degradation_features=False
    ).to(DEVICE)
    val_acc, ckpt_path = train_fusion_model(learned_mlp, train_loader, val_loader, "learned_mlp")
    learned_mlp.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    test_acc = eval_fusion_model(learned_mlp, test_loader)
    results["learned_mlp"] = {"val_acc": val_acc, "test_acc": test_acc}
    print(f"   Val acc: {val_acc:.4f}, Test acc: {test_acc:.4f}")

    # 5. Degradation-aware MLP (main proposed)
    print("\n5. Training degradation_aware_mlp...")
    deg_feat_dim = train_dataset.deg_feats.shape[1]
    deg_aware_mlp = DegradationAwareFusionMLP(
        num_classes=NUM_CLASSES,
        num_degradation_features=deg_feat_dim,
    ).to(DEVICE)
    val_acc, ckpt_path = train_fusion_model(deg_aware_mlp, train_loader, val_loader, "degradation_aware_mlp")
    deg_aware_mlp.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    test_acc = eval_fusion_model(deg_aware_mlp, test_loader)
    results["degradation_aware_mlp"] = {"val_acc": val_acc, "test_acc": test_acc}
    print(f"   Val acc: {val_acc:.4f}, Test acc: {test_acc:.4f}")

    # Save results
    df = pd.DataFrame([
        {"variant": k, **v} for k, v in results.items()
    ])
    df.to_csv(TABLE_DIR / "ablation_results.csv", index=False)
    print(f"\nAblation results saved to: {TABLE_DIR / 'ablation_results.csv'}")
    print(df.to_string())

    with open(CKPT_DIR / "fusion_results.json", 'w') as f:
        json.dump(results, f, indent=2)

    # Copy best checkpoint with friendly name
    import shutil
    best_da_ckpt = CKPT_DIR / "fusion_degradation_aware_best.pth"
    if (CKPT_DIR / "fusion_degradation_aware_mlp_best.pth").exists():
        shutil.copy(CKPT_DIR / "fusion_degradation_aware_mlp_best.pth", best_da_ckpt)

    print("\n[DONE] Fusion training complete.")
    return results


if __name__ == "__main__":
    main()
