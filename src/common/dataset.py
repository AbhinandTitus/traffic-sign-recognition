"""GTSRB dataset loader for classification."""

import json
import numpy as np
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import albumentations as A
from albumentations.pytorch import ToTensorV2

GTSRB_MEAN = [0.3398, 0.3117, 0.3210]
GTSRB_STD  = [0.2755, 0.2643, 0.2712]

PROCESSED_DIR = Path("/home/fortwolf/projects/img_proj/data/processed")
META_DIR = Path("/home/fortwolf/projects/img_proj/data/metadata")


def get_class_names() -> dict:
    mapping_path = META_DIR / "class_mapping.json"
    if mapping_path.exists():
        with open(mapping_path) as f:
            return {int(k): v for k, v in json.load(f).items()}
    return {i: str(i) for i in range(43)}


def get_specialist_classes() -> list:
    spec_path = META_DIR / "specialist_classes.json"
    if spec_path.exists():
        with open(spec_path) as f:
            return json.load(f)["specialist_classes"]
    return list(range(16))


def make_train_transform(img_size: int = 48) -> A.Compose:
    return A.Compose([
        A.Resize(img_size, img_size),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.CoarseDropout(max_holes=1, max_height=8, max_width=8, min_holes=1, p=0.2),
        A.Normalize(mean=GTSRB_MEAN, std=GTSRB_STD),
        ToTensorV2(),
    ])


def make_val_transform(img_size: int = 48) -> A.Compose:
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=GTSRB_MEAN, std=GTSRB_STD),
        ToTensorV2(),
    ])


class GTSRBDataset(Dataset):
    def __init__(
        self,
        split: str = "train",
        img_size: int = 48,
        transform=None,
        specialist_only: bool = False,
        specialist_classes: list = None,
    ):
        self.split = split
        self.specialist_only = specialist_only

        if transform is None:
            if split == "train":
                transform = make_train_transform(img_size)
            else:
                transform = make_val_transform(img_size)
        self.transform = transform

        # Determine which classes to include
        if specialist_only:
            self.active_classes = specialist_classes or get_specialist_classes()
            self.class_to_idx = {c: i for i, c in enumerate(sorted(self.active_classes))}
            self.num_classes = len(self.active_classes)
        else:
            self.active_classes = list(range(43))
            self.class_to_idx = {c: c for c in range(43)}
            self.num_classes = 43

        # Collect image paths and labels
        split_dir = PROCESSED_DIR / split
        self.samples = []
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            cls_id = int(cls_dir.name)
            if cls_id not in self.active_classes:
                continue
            label = self.class_to_idx[cls_id]
            for img_path in sorted(cls_dir.glob("*.png")):
                self.samples.append((img_path, label, cls_id))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label, orig_cls = self.samples[idx]
        img = np.array(Image.open(img_path).convert('RGB'))
        if self.transform:
            augmented = self.transform(image=img)
            img = augmented['image']
        return img, label


class CorruptedGTSRBDataset(Dataset):
    """Dataset for corrupted GTSRB images."""

    def __init__(
        self,
        corruption_type: str,
        severity: int,
        transform=None,
        img_size: int = 48,
    ):
        self.corruption_type = corruption_type
        self.severity = severity

        corruption_dir = Path("/home/fortwolf/projects/img_proj/data/processed/corruption_benchmark")
        self.img_dir = corruption_dir / corruption_type / f"severity_{severity}"

        if transform is None:
            transform = make_val_transform(img_size)
        self.transform = transform

        # Load GT labels
        gt_path = Path("/home/fortwolf/projects/img_proj/data/raw/gtsrb/GT-final_test.csv")
        self.labels = {}
        if gt_path.exists():
            import csv
            with open(gt_path) as f:
                reader = csv.DictReader(f, delimiter=';')
                for row in reader:
                    name = Path(row['Filename']).stem
                    self.labels[name] = int(row['ClassId'])

        # Collect samples
        self.samples = []
        if self.img_dir.exists():
            for img_path in sorted(self.img_dir.glob("*.png")):
                stem = img_path.stem
                if stem in self.labels:
                    self.samples.append((img_path, self.labels[stem]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = np.array(Image.open(img_path).convert('RGB'))
        if self.transform:
            augmented = self.transform(image=img)
            img = augmented['image']
        return img, label
