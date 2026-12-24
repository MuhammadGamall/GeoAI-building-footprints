"""Building change detection on the WHU change dataset (Christchurch, 2012 vs 2016).

Two methods are compared on the held-out test area:
  1. post-classification: the footprint model is run on each date and the two masks are differenced
  2. change model: a U-Net that takes both dates together (6 channels)

Steps: python change.py prepare | train | evaluate
"""
import argparse
import json
import time
from pathlib import Path

import albumentations as A
import geopandas as gpd
import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
from rasterio.enums import Resampling
from rasterio.features import shapes, sieve
from shapely.geometry import shape
from torch.utils.data import DataLoader, Dataset

ROOT = Path(r"D:\geoai")
SRC = ROOT / "data" / "whu_cd" / "extracted" / "Building change detection dataset_add" / "1. The two-period image data"
CACHE = ROOT / "data" / "whu_cd" / "cache"
RUN = ROOT / "runs_cd"
FOOTPRINT = ROOT / "runs_b4" / "best.pt"
RES = 0.3          # working resolution in metres (source is 0.2 m)
TILE = 512
VAL_FRACTION = 0.2  # right-hand strip of the training area, never sampled for training
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        sources = {"a": SRC / "2012" / "whole_image" / split / "image" / f"2012_{split}.tif",
                   "b": SRC / "2016" / "whole_image" / split / "image" / f"2016_{split}.tif",
                   "y": SRC / "change_label" / split / "change_label.tif"}
        with rasterio.open(sources["a"]) as s:
            h, w = round(s.height * s.res[1] / RES), round(s.width * s.res[0] / RES)
            t = s.transform * s.transform.scale(s.width / w, s.height / h)
        for key, path in sources.items():
            with rasterio.open(path) as s:
                if key == "y":
                    arr = (s.read(1, out_shape=(h, w), resampling=Resampling.nearest) > 0).astype(np.uint8)
                else:
                    arr = s.read([1, 2, 3], out_shape=(3, h, w), resampling=Resampling.average).transpose(1, 2, 0)
            np.save(CACHE / f"{split}_{key}.npy", arr)
        (CACHE / f"{split}_transform.json").write_text(json.dumps(list(t)[:6]))
        y = np.load(CACHE / f"{split}_y.npy")
        print(f"{split}: {w}x{h} px at {RES} m, change share {y.mean():.4f}", flush=True)
    y = np.load(CACHE / "train_y.npy")
    cut = int(y.shape[1] * (1 - VAL_FRACTION))
    print(f"train part change share {y[:, :cut].mean():.4f}, val strip {y[:, cut:].mean():.4f}")


def load(split):
    """Arrays for train / val / test. val is the right-hand strip of the training area."""
    base = "test" if split == "test" else "train"
    a, b, y = (np.load(CACHE / f"{base}_{k}.npy", mmap_mode="r") for k in "aby")
    if base == "train":
        cut = int(y.shape[1] * (1 - VAL_FRACTION))
        s = slice(0, cut) if split == "train" else slice(cut, None)
        a, b, y = a[:, s], b[:, s], y[:, s]
    return a, b, y


def normalise(img):
    return ((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


class Crops(Dataset):
    """Random crops; half of them are centred near a changed pixel."""

    def __init__(self, length):
        self.length = length
        self.data = None
        y = load("train")[2]
        ys, xs = np.nonzero(y[::16, ::16])
        self.positive = np.stack([ys * 16, xs * 16], 1)
        self.colour = A.Compose([A.RandomBrightnessContrast(p=0.5), A.HueSaturationValue(p=0.4),
                                 A.RandomGamma(p=0.3), A.GaussianBlur(p=0.1), A.GaussNoise(p=0.1)])

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        if self.data is None:
            self.data = load("train")
        a, b, y = self.data
        rng = np.random.default_rng(int(torch.randint(2**31, (1,))))
        h, w = y.shape
        if rng.random() < 0.5:
            cy, cx = self.positive[rng.integers(len(self.positive))]
            top, left = cy - rng.integers(TILE), cx - rng.integers(TILE)
        else:
            top, left = rng.integers(h - TILE), rng.integers(w - TILE)
        top, left = int(np.clip(top, 0, h - TILE - 1)), int(np.clip(left, 0, w - TILE - 1))
        win = (slice(top, top + TILE), slice(left, left + TILE))
        ia, ib, m = np.array(a[win]), np.array(b[win]), np.array(y[win])
        ia, ib = self.colour(image=ia)["image"], self.colour(image=ib)["image"]
        if rng.random() < 0.5:  # change is symmetric, so the dates can be swapped
            ia, ib = ib, ia
        x = np.concatenate([normalise(ia), normalise(ib)])
        k, flip = int(rng.integers(4)), rng.random() < 0.5
        x, m = np.rot90(x, k, (1, 2)), np.rot90(m, k)
        if flip:
            x, m = x[:, :, ::-1], m[:, ::-1]
        return torch.from_numpy(x.copy()), torch.from_numpy(m.copy().astype(np.float32))[None]


def change_model(pretrained):
    return smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None, in_channels=6, classes=1)


def starts(size, step):
    s = list(range(0, size - TILE + 1, step))
    if s[-1] + TILE < size:
        s.append(size - TILE)
    return s


def sliding(model, images):
    """Probability map over a large area; images is a list of HxWx3 arrays stacked on channels."""
    h, w = images[0].shape[:2]
    prob, count = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    coords = [(y, x) for y in starts(h, TILE - 128) for x in starts(w, TILE - 128)]
    for i in range(0, len(coords), 8):
        chunk = coords[i:i + 8]
        x = np.stack([np.concatenate([normalise(np.array(im[r:r + TILE, c:c + TILE])) for im in images])
                      for r, c in chunk])
        with torch.no_grad(), torch.autocast("cuda"):
            p = torch.sigmoid(model(torch.from_numpy(x).cuda()).float())[:, 0].cpu().numpy()
        for (r, c), q in zip(chunk, p):
            prob[r:r + TILE, c:c + TILE] += q
            count[r:r + TILE, c:c + TILE] += 1
    return prob / count


def pixel_scores(pred, truth):
    truth = np.asarray(truth) > 0
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"iou": tp / max(tp + fp + fn, 1), "f1": 2 * p * r / max(p + r, 1e-9), "precision": p, "recall": r}


def clean(mask, min_pixels):
    mask = mask.astype(np.uint8)
    return (sieve(mask, min_pixels) if min_pixels else mask).astype(bool)


def train(epochs, batch, samples):
    RUN.mkdir(exist_ok=True)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    dl = DataLoader(Crops(samples), batch_size=batch, num_workers=6, pin_memory=True,
                    persistent_workers=True, drop_last=True)
    va, vb, vy = load("val")
    model = change_model(True).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=epochs * len(dl))
    scaler = torch.amp.GradScaler("cuda")
    bce, dice = torch.nn.BCEWithLogitsLoss(), smp.losses.DiceLoss("binary")
    start, best = 0, 0.0
    if (RUN / "last.pt").exists():
        ck = torch.load(RUN / "last.pt", map_location="cuda", weights_only=True)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sch.load_state_dict(ck["sch"]); scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"], ck["best"]
    for epoch in range(start, epochs):
        t0, total = time.time(), 0.0
        model.train()
        for x, y in dl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                out = model(x)
                loss = bce(out, y) + dice(out, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            total += loss.item()
        model.eval()
        s = pixel_scores(sliding(model, [va, vb]) > 0.5, vy)
        if s["iou"] > best:
            best = s["iou"]
            torch.save(model.state_dict(), RUN / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch + 1, "best": best}, RUN / "last.pt")
        print(f"epoch {epoch + 1}/{epochs} loss={total / len(dl):.4f} val_iou={s['iou']:.4f} "
              f"val_f1={s['f1']:.4f} {(time.time() - t0) / 60:.1f} min", flush=True)


def best_setting(prob_val, truth, thresholds):
    """Pick threshold and minimum region size on the validation strip only."""
    options = [(t, n) for t in thresholds for n in (0, 100, 300, 600)]
    return max(options, key=lambda o: pixel_scores(clean(prob_val > o[0], o[1]), truth)["iou"])


def export(mask, built_2012, built_2016, transform, path):
    """Change polygons labelled new / removed / modified using the footprint masks."""
    rows = []
    labels = mask.astype(np.uint8)
    types = np.zeros_like(labels)
    types[mask & built_2016 & ~built_2012] = 1
    types[mask & built_2012 & ~built_2016] = 2
    for geom, value in shapes(labels, mask=mask, transform=transform):
        rows.append(shape(geom))
    g = gpd.GeoDataFrame(geometry=rows, crs="EPSG:2193")
    from rasterio.features import rasterize
    ids = rasterize([(geom, i + 1) for i, geom in enumerate(g.geometry)], out_shape=mask.shape,
                    transform=transform, dtype="int32")
    n = len(g) + 1
    total = np.bincount(ids.ravel(), minlength=n)[1:]
    new = np.bincount(ids.ravel(), weights=(types == 1).ravel(), minlength=n)[1:]
    gone = np.bincount(ids.ravel(), weights=(types == 2).ravel(), minlength=n)[1:]
    g["change"] = np.where(new > 0.5 * total, "new", np.where(gone > 0.5 * total, "removed", "modified"))
    g["area_m2"] = g.area.round(1)
    g.to_file(path, driver="GPKG")
    return g["change"].value_counts().to_dict()


def evaluate():
    foot = smp.Unet("efficientnet-b4", encoder_weights=None, classes=1)
    foot.load_state_dict(torch.load(FOOTPRINT, map_location="cpu", weights_only=True))
    foot.cuda().eval()
    chg = change_model(False)
    chg.load_state_dict(torch.load(RUN / "best.pt", map_location="cpu", weights_only=True))
    chg.cuda().eval()

    out = {}
    va, vb, vy = load("val")
    ta, tb, ty = load("test")
    val_a, val_b = sliding(foot, [va]) > 0.5, sliding(foot, [vb]) > 0.5
    test_a, test_b = sliding(foot, [ta]) > 0.5, sliding(foot, [tb]) > 0.5

    _, size = best_setting((val_a ^ val_b).astype(np.float32), vy, [0.5])
    post = clean(test_a ^ test_b, size)
    out["post_classification"] = {"min_pixels": size, **pixel_scores(post, ty)}

    thr, size = best_setting(sliding(chg, [va, vb]), vy, [0.3, 0.4, 0.5, 0.6, 0.7])
    mask = clean(sliding(chg, [ta, tb]) > thr, size)
    out["change_model"] = {"threshold": thr, "min_pixels": size, **pixel_scores(mask, ty)}

    t = rasterio.Affine(*json.loads((CACHE / "test_transform.json").read_text()))
    out["exported_polygons"] = export(mask, test_a, test_b, t, RUN / "test_changes.gpkg")
    (RUN / "metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "train", "evaluate"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--samples", type=int, default=2000)
    args = ap.parse_args()
    if args.step == "prepare":
        prepare()
    elif args.step == "train":
        train(args.epochs, args.batch, args.samples)
    else:
        evaluate()
