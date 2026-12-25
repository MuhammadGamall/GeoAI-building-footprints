"""High-resolution multi-class segmentation (sub-metre imagery + polygon labels).

Trains a U-Net on one GeoTIFF and its labelled polygons, holds out spatial blocks for testing,
turns the prediction into polygons and scores them object by object (IoU >= 0.5, one-to-one)
and by area. Optional baseline layers (e.g. another system's detections) are scored on the
same held-out blocks, so the comparison is like for like.

  python highres.py --image scene.tif --labels labels.gpkg --class-field class \
      --classes "Building under construction,Construction site,Construction waste" \
      --baseline "Building under construction=other_system_buc.gpkg" --out runs/hr --smoke
"""
import argparse
import os
import random
import time

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
import segmentation_models_pytorch as smp
import torch
from shapely import STRtree
from shapely.geometry import shape

CLASSES = {}                    # filled from --classes: {1: name, 2: name, ...}
BLOCK, TILE, FOLDS = 1024, 512, 5
NC = 4                          # background + classes, set in main()
TEST_FOLD, VAL_FOLD = 0, 1


def load(image_path, labels_path, field, burn_order):
    with rasterio.open(image_path) as src:
        image, transform, crs = src.read(), src.transform, src.crs
    truth = gpd.read_file(labels_path).to_crs(crs)
    truth = truth[truth.geometry.notna()].rename(columns={field: "class"})
    mask = np.zeros(image.shape[1:], np.uint8)
    for value in burn_order:      # later classes are drawn on top of earlier ones
        shapes = [(g, value) for g in truth[truth["class"] == CLASSES[value]].geometry]
        if shapes:
            features.rasterize(shapes, out=mask, transform=transform)
    return image, mask, truth, transform, crs


def assign_folds(mask):
    """Spread blocks over folds so that every fold gets a share of every class."""
    blocks = [(r, c) for r in range(0, mask.shape[0], BLOCK) for c in range(0, mask.shape[1], BLOCK)]
    counts = {b: np.bincount(mask[b[0]:b[0] + BLOCK, b[1]:b[1] + BLOCK].ravel(), minlength=NC)[1:NC]
              for b in blocks}
    total = np.maximum(sum(counts.values()), 1)
    order = sorted(blocks, key=lambda b: -(counts[b] / total).sum())
    load_, size, folds = np.zeros((FOLDS, NC - 1)), np.zeros(FOLDS), {}
    for b in order:
        share = counts[b] / total
        score = [(load_[f] * share).sum() + 0.01 * size[f] / len(blocks) for f in range(FOLDS)]
        f = int(np.argmin(score))
        folds[b] = f
        load_[f] += share
        size[f] += 1
    return folds


class Crops(torch.utils.data.Dataset):
    def __init__(self, image, mask, blocks, length, augment):
        self.image, self.mask, self.length, self.augment = image, mask, length, augment
        h, w = mask.shape
        self.blocks = [(r, c, min(BLOCK, h - r), min(BLOCK, w - c)) for r, c in blocks]
        self.positive = [b for b in self.blocks if mask[b[0]:b[0] + b[2], b[1]:b[1] + b[3]].any()]

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        rng = random.Random(None if self.augment else index)
        positive = self.positive and rng.random() < 0.7
        r, c, h, w = rng.choice(self.positive if positive else self.blocks)
        top = rng.randint(0, max(h - TILE, 0))
        left = rng.randint(0, max(w - TILE, 0))
        if positive:
            rows, cols = np.nonzero(self.mask[r:r + h, c:c + w])
            i = rng.randrange(len(rows))
            top = min(max(rows[i] - rng.randrange(TILE), 0), max(h - TILE, 0))
            left = min(max(cols[i] - rng.randrange(TILE), 0), max(w - TILE, 0))
        x = np.zeros((self.image.shape[0], TILE, TILE), np.float32)
        y = np.zeros((TILE, TILE), np.int64)
        rows, cols = min(TILE, h - top), min(TILE, w - left)
        window = (slice(r + top, r + top + rows), slice(c + left, c + left + cols))
        x[:, :rows, :cols] = self.image[(slice(None),) + window] / 255.0
        y[:rows, :cols] = self.mask[window]
        if self.augment:
            turns = rng.randrange(4)
            x, y = np.rot90(x, turns, (1, 2)), np.rot90(y, turns)
            if rng.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
            x = np.clip(x * rng.uniform(0.8, 1.2) + rng.uniform(-0.1, 0.1), 0, 1)
        return torch.from_numpy(x.copy().astype(np.float32)), torch.from_numpy(y.copy())


def loss_fn(logits, target):
    ce = torch.nn.functional.cross_entropy(logits, target)
    prob = logits.softmax(1)[:, 1:]
    hot = torch.nn.functional.one_hot(target, NC).permute(0, 3, 1, 2)[:, 1:].float()
    inter = (prob * hot).sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (prob.sum((0, 2, 3)) + hot.sum((0, 2, 3)) + 1)
    return ce + dice.mean()


def evaluate(model, loader, device):
    model.eval()
    matrix = torch.zeros(NC * NC, dtype=torch.int64)
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            matrix += torch.bincount((NC * y + pred).ravel(), minlength=NC * NC)
    m = matrix.reshape(NC, NC).float()
    iou = m.diag() / (m.sum(0) + m.sum(1) - m.diag()).clamp(min=1)
    return iou[1:].tolist()


def starts(length):
    last = max(length - TILE, 0)
    return sorted(set(list(range(0, last, TILE * 3 // 4)) + [last]))


def predict(model, image, device):
    _, h, w = image.shape
    total = np.zeros((NC, h, w), np.float16)
    ramp = np.minimum(np.arange(1, TILE + 1), np.arange(TILE, 0, -1)).astype(np.float32)
    weight = np.outer(ramp, ramp) / ramp.max() ** 2
    model.eval()
    with torch.no_grad():
        for top in starts(h):
            for left in starts(w):
                part = image[:, top:top + TILE, left:left + TILE]
                rows, cols = part.shape[1:]
                x = np.zeros((1, image.shape[0], TILE, TILE), np.float32)
                x[0, :, :rows, :cols] = part / 255.0
                prob = model(torch.from_numpy(x).to(device)).softmax(1)[0].cpu().numpy()
                total[:, top:top + rows, left:left + cols] += (prob * weight)[:, :rows, :cols]
    return total.argmax(0).astype(np.uint8)


def polygons(pred, value, transform, crs, min_area):
    binary = (pred == value).astype(np.uint8)
    binary = features.sieve(binary, int(min_area / abs(transform.a * transform.e)))
    found = (shape(g) for g, _ in features.shapes(binary, mask=binary, transform=transform))
    return gpd.GeoSeries([g.simplify(0.3).buffer(0) for g in found if g.area >= min_area], crs=crs)


def in_fold(geoms, fold, folds, transform):
    inverse = ~transform
    keep = []
    for g in geoms:
        p = g.representative_point()
        col, row = inverse * (p.x, p.y)
        block = (int(row // BLOCK) * BLOCK, int(col // BLOCK) * BLOCK)
        if folds.get(block) == fold:
            keep.append(g.buffer(0))
    return keep


def score(pred, truth):
    pairs = []
    tree = STRtree(truth) if truth else None
    for i, p in enumerate(pred):
        for j in (tree.query(p) if tree else []):
            t = truth[j]
            if p.intersects(t):
                inter = p.intersection(t).area
                pairs.append((inter / (p.area + t.area - inter), i, j))
    used_p, used_t, hits = set(), set(), 0
    for iou, i, j in sorted(pairs, reverse=True):
        if i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            hits += iou >= 0.5
    precision = hits / len(pred) if pred else 0.0
    recall = hits / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
    a, b = gpd.GeoSeries(pred).union_all(), gpd.GeoSeries(truth).union_all()
    inter = a.intersection(b).area
    area_iou = inter / (a.area + b.area - inter) if a.area + b.area else 0.0
    return "n=%3d  precision %.2f  recall %.2f  F1 %.2f  area IoU %.2f" % (
        len(pred), precision, recall, f1, area_iou), f1


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--image", required=True)
    args.add_argument("--labels", required=True)
    args.add_argument("--class-field", default="class")
    args.add_argument("--classes", required=True, help="comma-separated class values, in burn order")
    args.add_argument("--baseline", action="append", default=[], help="CLASS=path, repeatable")
    args.add_argument("--out", default="runs/highres")
    args.add_argument("--epochs", type=int, default=30)
    args.add_argument("--steps", type=int, default=150)
    args.add_argument("--batch", type=int, default=4)
    args.add_argument("--weights", default="imagenet")
    args.add_argument("--encoder", default="resnet34", help="any segmentation_models_pytorch encoder")
    args.add_argument("--smoke", action="store_true")
    a = args.parse_args()
    global NC
    names = [c.strip() for c in a.classes.split(",")]
    CLASSES.update({i + 1: n for i, n in enumerate(names)})
    NC = len(names) + 1
    baselines = dict(b.split("=", 1) for b in a.baseline)
    if a.smoke:
        a.epochs, a.steps, a.out = 1, 3, os.path.join(a.out, "smoke")
    os.makedirs(a.out, exist_ok=True)
    random.seed(0)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else ("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
    print("Device:", device)

    image, mask, truth, transform, crs = load(a.image, a.labels, a.class_field, list(CLASSES))
    folds = assign_folds(mask)
    test = [b for b, f in folds.items() if f == TEST_FOLD]
    val = [b for b, f in folds.items() if f == VAL_FOLD]
    train = [b for b, f in folds.items() if f not in (TEST_FOLD, VAL_FOLD)]
    print("Image %s, blocks train/val/test %d/%d/%d" % (image.shape, len(train), len(val), len(test)))

    model = smp.Unet(a.encoder, encoder_weights=None if a.weights == "none" else a.weights,
                     in_channels=image.shape[0], classes=NC).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.epochs * a.steps)
    loader = torch.utils.data.DataLoader(
        Crops(image, mask, train, a.steps * a.batch, True), batch_size=a.batch, drop_last=True)
    checker = torch.utils.data.DataLoader(
        Crops(image, mask, val, 4 if a.smoke else 200, False), batch_size=a.batch)

    best, path = -1.0, os.path.join(a.out, "best.pt")
    for epoch in range(a.epochs):
        model.train()
        start, running = time.time(), 0.0
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            schedule.step()
            running += loss.item()
        iou = evaluate(model, checker, device)
        mean = sum(iou) / len(iou)
        if mean > best:
            best = mean
            torch.save(model.state_dict(), path)
        print("epoch %2d  loss %.3f  val IoU %s  %.0fs" % (epoch + 1, running / a.steps,
              " ".join("%.2f" % v for v in iou), time.time() - start), flush=True)

    model.load_state_dict(torch.load(path, map_location=device))
    print("Predicting the whole image...", flush=True)
    pred = predict(model, image, device)

    report = []
    for value, name in CLASSES.items():
        gt = list(truth[truth["class"] == name].geometry)
        sizes = [100] if a.smoke else [5, 20, 50, 100]
        chosen = max(sizes, key=lambda s: score(
            in_fold(polygons(pred, value, transform, crs, s), VAL_FOLD, folds, transform),
            in_fold(gt, VAL_FOLD, folds, transform))[1])
        ours = polygons(pred, value, transform, crs, chosen)
        if len(ours):
            gpd.GeoDataFrame({"class": [name] * len(ours)}, geometry=ours).to_file(
                os.path.join(a.out, "predictions.gpkg"), layer="class_%d" % value)
        test_gt = in_fold(gt, TEST_FOLD, folds, transform)
        report.append("%s (test polygons: %d, min area %d m2)" % (name, len(test_gt), chosen))
        report.append("  model     " + score(in_fold(ours, TEST_FOLD, folds, transform), test_gt)[0])
        if name in baselines:
            v = gpd.read_file(baselines[name]).to_crs(crs)
            v = list(v[v.geometry.notna()].geometry)
            report.append("  baseline  " + score(in_fold(v, TEST_FOLD, folds, transform), test_gt)[0])
    text = "\n".join(report)
    print(text)
    with open(os.path.join(a.out, "compare.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print("Saved in " + a.out)


if __name__ == "__main__":
    main()
