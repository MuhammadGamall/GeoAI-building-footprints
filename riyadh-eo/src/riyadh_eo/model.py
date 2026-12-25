"""U-Net land-cover model on annual Sentinel-2 composites (built / vegetation / open land / water).

Training labels are Esri annual land cover (a model product itself, so scores below are
*agreement with Esri*, not accuracy against field truth). The point of training our own model:
Esri stops at 2023, our composites run to 2026, and one model applied to every year gives
year-to-year consistent maps for change analysis.

Split (no leakage):
  * space: the AOI is cut into 2.56 km blocks, 5 folds; fold 0 = test, fold 1 = validation
  * time:  train on 2019-2021, validate on 2022, test on 2023 (a year the model never saw)
Baseline reported next to the model: "persistence" = Esri 2022 map used as the 2023 prediction.
"""
import argparse
import json
import random
import time

import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from . import config
from .features import CHANNELS, load_year
from .labels import CLASSES

BLOCK, TILE, FOLDS = 256, 256, 5
TRAIN_YEARS, VAL_YEAR, TEST_YEAR = [2019, 2020, 2021], 2022, 2023


def read_label(year):
    with rasterio.open(config.WORK / "labels" / f"lulc_{year}.tif") as src:
        return src.read(1)


def block_folds(h, w, seed=0):
    rng = np.random.default_rng(seed)
    nb = (h // BLOCK) * (w // BLOCK)
    f = rng.permutation(np.arange(nb) % FOLDS)
    grid = f.reshape(h // BLOCK, w // BLOCK)
    return grid


def fold_mask(grid, h, w, folds):
    m = np.isin(grid, folds).repeat(BLOCK, 0).repeat(BLOCK, 1)
    out = np.zeros((h, w), bool)
    out[: m.shape[0], : m.shape[1]] = m
    return out


def crops(x, y, grid, folds, n, rng, augment):
    """Random TILE crops whose top-left block is in `folds`; pixels outside the folds are ignored."""
    h, w = y.shape
    blocks = np.argwhere(np.isin(grid, folds))
    allowed = fold_mask(grid, h, w, folds)
    xs, ys = [], []
    for _ in range(n):
        by, bx = blocks[rng.integers(len(blocks))]
        r0, c0 = by * BLOCK, bx * BLOCK
        xi = torch.from_numpy(x[:, r0:r0 + TILE, c0:c0 + TILE].astype(np.float32))
        yi = y[r0:r0 + TILE, c0:c0 + TILE].astype(np.int64)
        yi = np.where(allowed[r0:r0 + TILE, c0:c0 + TILE], yi, 255)
        yi = torch.from_numpy(yi)
        if augment:
            k = int(rng.integers(4))
            xi, yi = torch.rot90(xi, k, (1, 2)), torch.rot90(yi, k, (0, 1))
            if rng.random() < 0.5:
                xi, yi = xi.flip(2), yi.flip(1)
        xs.append(xi)
        ys.append(yi)
    return torch.stack(xs), torch.stack(ys)


def scores(pred, true, n=4):
    ok = true != 255
    p, t = pred[ok].astype(np.int64), true[ok].astype(np.int64)
    cm = np.bincount(t * n + p, minlength=n * n).reshape(n, n)
    tp = np.diag(cm).astype(float)
    iou = tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)
    f1 = 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)
    return {"overall_accuracy": float(tp.sum() / max(cm.sum(), 1)),
            "iou": {c: round(float(v), 3) for c, v in zip(CLASSES, iou)},
            "f1": {c: round(float(v), 3) for c, v in zip(CLASSES, f1)},
            "pixels": int(cm.sum())}


@torch.no_grad()
def predict(model, x, device, tile=512, stride=448):
    """Sliding-window prediction with a linear-ramp blend; returns class map and softmax probs."""
    c, h, w = x.shape
    acc = torch.zeros((4, h, w), dtype=torch.float32)
    wsum = torch.zeros((h, w), dtype=torch.float32)
    ramp = torch.minimum(torch.arange(1, tile + 1), torch.arange(tile, 0, -1)).float()
    wt = torch.outer(ramp, ramp) / ramp.max() ** 2
    rows = list(range(0, max(h - tile, 0) + 1, stride)) + [max(h - tile, 0)]
    cols = list(range(0, max(w - tile, 0) + 1, stride)) + [max(w - tile, 0)]
    model.eval()
    for r in sorted(set(rows)):
        for q in sorted(set(cols)):
            patch = torch.from_numpy(x[:, r:r + tile, q:q + tile].astype(np.float32))[None].to(device)
            ph, pw = patch.shape[-2:]
            pad = (0, (32 - pw % 32) % 32, 0, (32 - ph % 32) % 32)
            prob = F.softmax(model(F.pad(patch, pad)), 1)[0, :, :ph, :pw].float().cpu()
            acc[:, r:r + ph, q:q + pw] += prob * wt[:ph, :pw]
            wsum[r:r + ph, q:q + pw] += wt[:ph, :pw]
    prob = acc / wsum.clamp(min=1e-6)
    return prob.argmax(0).numpy().astype(np.uint8), prob.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = config.OUT / "model"
    out.mkdir(parents=True, exist_ok=True)

    data = {y: (load_year(y)[0], read_label(y)) for y in TRAIN_YEARS + [VAL_YEAR, TEST_YEAR]}
    h, w = data[TEST_YEAR][1].shape
    grid = block_folds(h, w)
    train_folds, val_folds, test_folds = [2, 3, 4], [1], [0]

    # class weights from training pixels (open land dominates Riyadh's outskirts)
    counts = np.zeros(4)
    for y in TRAIN_YEARS:
        lab = data[y][1][fold_mask(grid, h, w, train_folds)]
        counts += np.bincount(lab[lab != 255], minlength=4)[:4]
    weights = torch.tensor((counts.sum() / np.maximum(counts, 1)) ** 0.5, dtype=torch.float32)
    weights = (weights / weights.mean()).to(device)
    print("train pixel share", dict(zip(CLASSES, np.round(counts / counts.sum(), 3))), flush=True)

    model = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=len(CHANNELS), classes=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-4, total_steps=a.epochs * a.steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best, history = -1, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for _ in range(a.steps):
            y = TRAIN_YEARS[rng.integers(len(TRAIN_YEARS))]
            xb, yb = crops(*data[y], grid, train_folds, a.batch, rng, True)
            xb, yb = xb.to(device), yb.to(device)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                loss = F.cross_entropy(model(xb), yb, weight=weights, ignore_index=255)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        xv, yv = data[VAL_YEAR]
        pred, _ = predict(model, xv, device)
        s = scores(pred[fold_mask(grid, h, w, val_folds)], yv[fold_mask(grid, h, w, val_folds)])
        miou = float(np.mean(list(s["iou"].values())[:3]))
        history.append({"epoch": ep, "loss": tot / a.steps, "val_miou": miou, **s["iou"]})
        print(f"epoch {ep:2d} loss {tot / a.steps:.3f} val mIoU {miou:.3f} {s['iou']} {time.time() - t0:.0f}s", flush=True)
        if miou > best:
            best = miou
            torch.save(model.state_dict(), out / "unet_landcover.pt")

    model.load_state_dict(torch.load(out / "unet_landcover.pt", map_location=device))
    test = fold_mask(grid, h, w, test_folds)
    xt, yt = data[TEST_YEAR]
    pred, _ = predict(model, xt, device)
    persistence = read_label(VAL_YEAR)
    report = {
        "split": {"test_year": TEST_YEAR, "test_blocks": "fold 0 of 5 (2.56 km blocks)",
                  "train_years": TRAIN_YEARS, "val_year": VAL_YEAR},
        "unet_vs_esri_2023_test_blocks": scores(pred[test], yt[test]),
        "baseline_esri2022_as_2023": scores(persistence[test], yt[test]),
        "history": history,
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    np.save(out / "folds.npy", grid)
    print(json.dumps({k: report[k] for k in ("unet_vs_esri_2023_test_blocks", "baseline_esri2022_as_2023")}, indent=1))


if __name__ == "__main__":
    main()
