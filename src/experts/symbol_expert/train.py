#!/usr/bin/env python3
"""Training script for Symbol Expert (Expert 1) - EfficientNet-B0 on GTSRB."""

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
from src.experts.symbol_expert.model import SymbolExpert
from src.common.dataset import GTSRBDataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Config
NUM_CLASSES = 43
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

    acc = correct / total
    avg_loss = total_loss / total
    return avg_loss, acc, np.array(all_preds), np.array(all_labels)


def main():
    print("=" * 60)
    print("Training Symbol Expert (EfficientNet-B0)")
    print(f"Device: {DEVICE}")
    print("=" * 60)

    # Check if already trained
    best_ckpt = CKPT_DIR / "symbol_expert_best.pth"
    if best_ckpt.exists():
        # Check if results exist
        results_path = CKPT_DIR / "symbol_expert_results.json"
        if results_path.exists():
            print(f"[SKIP] Symbol expert already trained. Loading from {best_ckpt}")
            return

    torch.backends.cudnn.benchmark = True

    # Data
    train_dataset = GTSRBDataset(split="train", img_size=IMG_SIZE)
    val_dataset = GTSRBDataset(split="val", img_size=IMG_SIZE)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE * 2, shuffle=False,
        num_workers=4, pin_memory=True
    )

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # Model
    model = SymbolExpert(num_classes=NUM_CLASSES, pretrained=True).to(DEVICE)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss, optimizer, scheduler
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    scaler = GradScaler()

    best_val_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, scaler, DEVICE)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step()

        elapsed = time.time() - t0
        lr = scheduler.get_last_lr()[0]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(lr)

        print(f"Epoch {epoch:03d}/{EPOCHS} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
              f"lr={lr:.2e} | {elapsed:.1f}s")

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, best_ckpt)
            print(f"  [SAVED] New best val_acc={val_acc:.4f}")

        # Save periodic checkpoints
        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
            }, CKPT_DIR / f"symbol_expert_epoch{epoch}.pth")

    # Save training history
    with open(LOG_DIR / "symbol_expert_history.json", 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\n[DONE] Best val_acc: {best_val_acc:.4f}")
    print(f"Checkpoint: {best_ckpt}")

    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_dataset = GTSRBDataset(split="test", img_size=IMG_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=4)

    # Load best model
    ckpt = torch.load(best_ckpt, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])

    test_loss, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, DEVICE)
    print(f"Test accuracy: {test_acc:.4f}")

    # Per-class accuracy
    from sklearn.metrics import classification_report, f1_score
    macro_f1 = f1_score(test_labels, test_preds, average='macro')
    print(f"Macro F1: {macro_f1:.4f}")

    results = {
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,
        "test_loss": test_loss,
        "macro_f1": macro_f1,
        "epochs_trained": EPOCHS,
        "model": "EfficientNet-B0",
        "num_classes": NUM_CLASSES,
    }
    with open(CKPT_DIR / "symbol_expert_results.json", 'w') as f:
        json.dump(results, f, indent=2)

    # Save predictions for fusion
    np.save(CKPT_DIR / "symbol_expert_test_preds.npy", test_preds)
    np.save(CKPT_DIR / "symbol_expert_test_labels.npy", test_labels)

    print("\nResults saved.")
    return results


if __name__ == "__main__":
    main()
