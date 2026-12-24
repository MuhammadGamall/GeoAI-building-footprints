"""Leak-free post-classification: train the footprint model on the change-detection training area only.

The WHU aerial building set used by train.py covers the same city and may overlap the change test area,
so its score on that area can be optimistic. This script removes that doubt.
Run after change.py (prepare, train, evaluate).
"""
import json
import time

import albumentations as A
import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
from rasterio.enums import Resampling
from torch.utils.data import DataLoader, Dataset

from change import (CACHE, RUN, SRC, TILE, VAL_FRACTION, best_setting, change_model, clean, export, load,
                    normalise, pixel_scores, sliding)

EPOCHS, BATCH, SAMPLES = 30, 8, 2000


def prepare_labels():
    shape = np.load(CACHE / "train_y.npy", mmap_mode="r").shape
    for key, year in (("la", "2012"), ("lb", "2016")):
        with rasterio.open(SRC / year / "whole_image" / "train" / "label" / f"{year}_train.tif") as s:
            a = (s.read(1, out_shape=shape, resampling=Resampling.nearest) > 0).astype(np.uint8)
        np.save(CACHE / f"train_{key}.npy", a)
        print(year, "building share", round(float(a.mean()), 4), flush=True)


class Crops(Dataset):
    """Random crops from either date of the training part (validation strip excluded)."""

    def __init__(self):
        self.data = None
        self.positive = []
        for key in ("la", "lb"):
            lab = np.load(CACHE / f"train_{key}.npy", mmap_mode="r")
            cut = int(lab.shape[1] * (1 - VAL_FRACTION))
            ys, xs = np.nonzero(lab[::16, :cut:16])
            self.positive.append(np.stack([ys * 16, xs * 16], 1))
        self.tf = A.Compose([A.Affine(scale=(0.7, 1.4), rotate=(-20, 20), p=0.5),
                             A.RandomBrightnessContrast(p=0.5), A.HueSaturationValue(p=0.4),
                             A.RandomGamma(p=0.3), A.GaussianBlur(p=0.15), A.GaussNoise(p=0.15)])

    def __len__(self):
        return SAMPLES

    def __getitem__(self, i):
        if self.data is None:
            a, b, _ = load("train")
            w = a.shape[1]
            self.data = [(a, np.load(CACHE / "train_la.npy", mmap_mode="r")[:, :w]),
                         (b, np.load(CACHE / "train_lb.npy", mmap_mode="r")[:, :w])]
        rng = np.random.default_rng(int(torch.randint(2**31, (1,))))
        date = int(rng.integers(2))
        img, lab = self.data[date]
        h, w = lab.shape
        if rng.random() < 0.5:
            cy, cx = self.positive[date][rng.integers(len(self.positive[date]))]
            top, left = cy - rng.integers(TILE), cx - rng.integers(TILE)
        else:
            top, left = rng.integers(h - TILE), rng.integers(w - TILE)
        top, left = int(np.clip(top, 0, h - TILE - 1)), int(np.clip(left, 0, w - TILE - 1))
        win = (slice(top, top + TILE), slice(left, left + TILE))
        out = self.tf(image=np.array(img[win]), mask=np.array(lab[win]))
        m, k = out["mask"], int(rng.integers(4))
        x, m = np.rot90(normalise(out["image"]), k, (1, 2)), np.rot90(m, k)
        if rng.random() < 0.5:
            x, m = x[:, :, ::-1], m[:, ::-1]
        return torch.from_numpy(x.copy()), torch.from_numpy(m.copy().astype(np.float32))[None]


def train():
    torch.manual_seed(0)
    dl = DataLoader(Crops(), batch_size=BATCH, num_workers=6, pin_memory=True,
                    persistent_workers=True, drop_last=True)
    va, vb = load("val")[:2]
    w = va.shape[1]
    vl = np.concatenate([np.load(CACHE / f"train_{k}.npy", mmap_mode="r")[:, -w:] for k in ("la", "lb")])
    model = smp.Unet("efficientnet-b4", encoder_weights="imagenet", classes=1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=EPOCHS * len(dl))
    scaler = torch.amp.GradScaler("cuda")
    bce, dice = torch.nn.BCEWithLogitsLoss(), smp.losses.DiceLoss("binary")
    best = 0.0
    for epoch in range(EPOCHS):
        t0 = time.time()
        model.train()
        for x, y in dl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                out = model(x)
                loss = bce(out, y) + dice(out, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        model.eval()
        s = pixel_scores(np.concatenate([sliding(model, [va]), sliding(model, [vb])]) > 0.5, vl)
        if s["iou"] > best:
            best = s["iou"]
            torch.save(model.state_dict(), RUN / "footprint.pt")
        print(f"epoch {epoch + 1}/{EPOCHS} val_building_iou={s['iou']:.4f} {(time.time() - t0) / 60:.1f} min",
              flush=True)


def evaluate():
    foot = smp.Unet("efficientnet-b4", encoder_weights=None, classes=1)
    foot.load_state_dict(torch.load(RUN / "footprint.pt", map_location="cpu", weights_only=True))
    foot.cuda().eval()
    va, vb, vy = load("val")
    ta, tb, ty = load("test")
    _, size = best_setting((sliding(foot, [va]) > 0.5) ^ (sliding(foot, [vb]) > 0.5), vy, [0.5])
    a, b = sliding(foot, [ta]) > 0.5, sliding(foot, [tb]) > 0.5
    out = json.loads((RUN / "metrics.json").read_text())
    out["post_classification_leak_free"] = {"min_pixels": size, **pixel_scores(clean(a ^ b, size), ty)}

    chg = change_model(False)
    chg.load_state_dict(torch.load(RUN / "best.pt", map_location="cpu", weights_only=True))
    chg.cuda().eval()
    cfg = out["change_model"]
    mask = clean(sliding(chg, [ta, tb]) > cfg["threshold"], cfg["min_pixels"])
    t = rasterio.Affine(*json.loads((CACHE / "test_transform.json").read_text()))
    out["exported_polygons"] = export(mask, a, b, t, RUN / "test_changes.gpkg")
    (RUN / "metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    prepare_labels()
    train()
    evaluate()
