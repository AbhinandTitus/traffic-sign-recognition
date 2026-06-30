#!/usr/bin/env python3
"""
Extract and save expert logits + degradation features for fusion training.
Runs both experts on train/val/test splits and saves numpy arrays.
"""

import sys
import numpy as np
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.experts.symbol_expert.model import SymbolExpert
from src.experts.specialist_expert.model import SpecialistExpert
from src.common.dataset import GTSRBDataset
from src.utils.degradation_features import extract_from_tensor, NUM_DEGRADATION_FEATURES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_DIR = Path("/home/fortwolf/projects/img_proj/outputs/checkpoints")
FEAT_DIR = CKPT_DIR / "fusion_features"
FEAT_DIR.mkdir(parents=True, exist_ok=True)

SPECIALIST_CLASSES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 32, 41, 42]
NUM_CLASSES = 43
IMG_SIZE = 48
BATCH_SIZE = 128


def load_symbol_expert():
    model = SymbolExpert(num_classes=NUM_CLASSES, pretrained=False).to(DEVICE)
    ckpt_path = CKPT_DIR / "symbol_expert_best.pth"
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Loaded symbol expert: {ckpt_path}")
    return model


def load_specialist_expert():
    model = SpecialistExpert(
        num_classes=NUM_CLASSES,
        num_specialist_classes=len(SPECIALIST_CLASSES),
        specialist_class_ids=SPECIALIST_CLASSES,
        pretrained=False
    ).to(DEVICE)
    ckpt_path = CKPT_DIR / "specialist_expert_best.pth"
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Loaded specialist expert: {ckpt_path}")
    return model


@torch.no_grad()
def extract_split_features(symbol_model, specialist_model, split: str):
    done_marker = FEAT_DIR / f".{split}_done"
    if done_marker.exists():
        print(f"  [SKIP] {split} features already extracted.")
        return

    dataset = GTSRBDataset(split=split, img_size=IMG_SIZE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    all_e1_logits = []
    all_e2_logits = []
    all_deg_feats = []
    all_labels = []

    for imgs, labels in tqdm(loader, desc=f"Extracting {split}"):
        imgs = imgs.to(DEVICE)

        # Extract degradation features before normalization matters - use the tensor
        deg_feats = extract_from_tensor(imgs)  # (B, 7)

        with autocast():
            # Expert 1 (symbol expert)
            e1_logits = symbol_model(imgs)  # (B, 43)

            # Expert 2 (specialist expert - full space logits)
            e2_full_logits = specialist_model.forward_full_space(imgs)  # (B, 43)

        all_e1_logits.append(e1_logits.cpu().float().numpy())
        all_e2_logits.append(e2_full_logits.cpu().float().numpy())
        all_deg_feats.append(deg_feats.numpy())
        all_labels.append(labels.numpy())

    e1_arr = np.concatenate(all_e1_logits, axis=0)
    e2_arr = np.concatenate(all_e2_logits, axis=0)
    deg_arr = np.concatenate(all_deg_feats, axis=0)
    lbl_arr = np.concatenate(all_labels, axis=0)

    np.save(FEAT_DIR / f"expert1_{split}_logits.npy", e1_arr)
    np.save(FEAT_DIR / f"expert2_{split}_logits.npy", e2_arr)
    np.save(FEAT_DIR / f"degradation_{split}_features.npy", deg_arr)
    np.save(FEAT_DIR / f"labels_{split}.npy", lbl_arr)

    done_marker.touch()
    print(f"  Saved: {split} ({len(lbl_arr)} samples)")


def main():
    print("=" * 60)
    print("Extracting Fusion Features")
    print("=" * 60)

    symbol_model = load_symbol_expert()
    specialist_model = load_specialist_expert()

    for split in ["train", "val", "test"]:
        extract_split_features(symbol_model, specialist_model, split)

    print("\n[DONE] Feature extraction complete.")
    print(f"Saved to: {FEAT_DIR}")


if __name__ == "__main__":
    main()
