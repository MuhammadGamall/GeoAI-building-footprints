"""Shared dataset, model and metric code."""
import os
from pathlib import Path

import albumentations as A
import numpy as np
import segmentation_models_pytorch as smp
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(r"D:\geoai")
DATA = ROOT / "data" / "whu"
RUNS = ROOT / os.environ.get("GEOAI_RUN", "runs")
ENCODER = os.environ.get("GEOAI_ENCODER", "resnet34")
STRONG_AUG = os.environ.get("GEOAI_AUG") == "strong"


def find_split(split):
    """Return (image_dir, label_dir) for train / val / test inside the extracted WHU archive."""
    aliases = {"train": ("train",), "val": ("val", "validation"), "test": ("test",)}[split]
    for d in [DATA, *DATA.rglob("*")]:
        if not d.is_dir() or d.name.lower() not in aliases:
            continue
        subs = {s.name.lower(): s for s in d.iterdir() if s.is_dir()}
        img = subs.get("image") or subs.get("images")
        lab = subs.get("label") or subs.get("labels") or subs.get("mask")
        if img and lab:
            return img, lab
    raise FileNotFoundError(f"No image/label folders for split '{split}' under {DATA}")


def pairs(split):
    img_dir, lab_dir = find_split(split)
    labels = {p.stem: p for p in lab_dir.iterdir() if p.suffix.lower() in (".tif", ".tiff", ".png")}
    items = [(p, labels[p.stem]) for p in sorted(img_dir.iterdir()) if p.stem in labels]
    if not items:
        raise RuntimeError(f"No matching image/label pairs in {img_dir}")
    return items


class Buildings(Dataset):
    def __init__(self, split, augment=False):
        self.items = pairs(split)
        tf = []
        if augment:
            tf += [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5),
                   A.RandomBrightnessContrast(p=0.4), A.HueSaturationValue(p=0.3)]
        if augment and STRONG_AUG:
            tf += [A.Affine(scale=(0.7, 1.4), rotate=(-20, 20), p=0.5),
                   A.RandomGamma(p=0.3), A.GaussianBlur(p=0.15), A.GaussNoise(p=0.15)]
        tf += [A.Normalize(), ToTensorV2()]
        self.tf = A.Compose(tf)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ip, lp = self.items[i]
        img = np.array(Image.open(ip).convert("RGB"))
        mask = (np.array(Image.open(lp).convert("L")) > 0).astype(np.float32)
        out = self.tf(image=img, mask=mask)
        return out["image"], out["mask"].unsqueeze(0)


def build_model(pretrained=True):
    return smp.Unet(ENCODER, encoder_weights="imagenet" if pretrained else None, classes=1)


class Metrics:
    """Pixel-level counts for the building class, accumulated over the whole split."""

    def __init__(self):
        self.tp = self.fp = self.fn = 0

    def update(self, logits, target, threshold=0.5):
        pred = torch.sigmoid(logits.float()) > threshold
        t = target > 0.5
        self.tp += (pred & t).sum().item()
        self.fp += (pred & ~t).sum().item()
        self.fn += (~pred & t).sum().item()

    def result(self):
        e = 1e-9
        p = self.tp / (self.tp + self.fp + e)
        r = self.tp / (self.tp + self.fn + e)
        return {"iou": self.tp / (self.tp + self.fp + self.fn + e),
                "f1": 2 * p * r / (p + r + e), "precision": p, "recall": r}
