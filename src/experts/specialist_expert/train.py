#!/usr/bin/env python3
"""Training script for Specialist Expert (Expert 2) - Speed limit specialist."""

import os
import sys
import json
import time
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from src.experts.specialist_expert.model import SpecialistExpert
from src.common.dataset import GTSRBDataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Specialist classes: speed limits (0-8) + confusable signs
SPECIALIST_CLASSES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 32, 41, 42]
NUM_SPECIALIST_CLASSES = len(SPECIALIST_CLASSES)

BATCH_SIZE = 64
EPOCHS = 40
LR = 1e-3
WEIGHT_DECAY = 0.01
IMG_SIZE = 48
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CKPT_DIR = Path("/home/fortwolf/projects/img_proj/outputs/checkpoints")
LOG_DIR = Path("/home/fortwolf/projects/img_proj/outputs/logs")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


def train_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for imgs, labels in tqdm(loader, desc="Train", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        with autocast():
            logits = model(imgs)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for imgs, labels in tqdm(loader, desc="Eval", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        with autocast():
            logits = model(imgs)
            loss = criterion(logits, labels)

        total_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


def main():
    print("=" * 60)
    print("Training Specialist Expert (Speed-Limit Specialist)")
    print(f"Specialist classes: {SPECIALIST_CLASSES}")
    print(f"Device: {DEVICE}")
    print("=" * 60)

    best_ckpt = CKPT_DIR / "specialist_expert_best.pth"
    if best_ckpt.exists():
        results_path = CKPT_DIR / "specialist_expert_results.json"
        if results_path.exists():
            print(f"[SKIP] Specialist expert already trained.")
            return

    torch.backends.cudnn.benchmark = True

    # Create specialist datasets (only specialist classes)
    train_dataset = GTSRBDataset(
        split="train", img_size=IMG_SIZE,
        specialist_only=True, specialist_classes=SPECIALIST_CLASSES
    )
    val_dataset = GTSRBDataset(
        split="val", img_size=IMG_SIZE,
        specialist_only=True, specialist_classes=SPECIALIST_CLASSES
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE * 2, shuffle=False,
        num_workers=4, pin_memory=True
    )

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    print(f"Specialist classes: {NUM_SPECIALIST_CLASSES}")

    # Model
    model = SpecialistExpert(
        num_classes=43,
        num_specialist_classes=NUM_SPECIALIST_CLASSES,
        specialist_class_ids=SPECIALIST_CLASSES,
        pretrained=True
    ).to(DEVICE)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    scaler = GradScaler()

    best_val_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, scaler, DEVICE)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch:03d}/{EPOCHS} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | {elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'specialist_classes': SPECIALIST_CLASSES,
                'num_specialist_classes': NUM_SPECIALIST_CLASSES,
            }, best_ckpt)
            print(f"  [SAVED] New best val_acc={val_acc:.4f}")

    with open(LOG_DIR / "specialist_expert_history.json", 'w') as f:
        json.dump(history, f, indent=2)

    # Test evaluation on specialist classes
    print("\nEvaluating on specialist test set...")
    test_dataset = GTSRBDataset(
        split="test", img_size=IMG_SIZE,
        specialist_only=True, specialist_classes=SPECIALIST_CLASSES
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=4)

    ckpt = torch.load(best_ckpt, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])

    test_loss, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, DEVICE)
    print(f"Specialist test accuracy: {test_acc:.4f}")

    from sklearn.metrics import f1_score
    macro_f1 = f1_score(test_labels, test_preds, average='macro')

    results = {
        "best_val_acc": best_val_acc,
        "specialist_test_acc": test_acc,
        "specialist_macro_f1": macro_f1,
        "specialist_classes": SPECIALIST_CLASSES,
        "num_specialist_classes": NUM_SPECIALIST_CLASSES,
        "epochs_trained": EPOCHS,
        "model": "EfficientNet-B0-Specialist",
    }
    with open(CKPT_DIR / "specialist_expert_results.json", 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n[DONE] Best val_acc: {best_val_acc:.4f}, Test acc: {test_acc:.4f}")
    return results


if __name__ == "__main__":
    main()
