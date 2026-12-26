"""Fine-tune on other parts of the same Maxar scenes; the 4 evaluated windows per city stay unseen."""
import json
import random

import numpy as np
import rasterio
import torch
from pyproj import Transformer
from rasterio import features
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from shapely import STRtree
from shapely.geometry import box, shape
from shapely.ops import transform as sh_transform

from run import AREAS, MEAN, OUT, RES, SIZE, STD, TILE, build_model, objects, overture, predict, RUNS

random.seed(0)
torch.manual_seed(0)
report = json.load(open(f"{OUT}/report.json"))
tiles = json.load(open(r"D:\geoai\maxar\tiles2.json"))
SIDE = TILE * RES


def windows():
    data = []
    for key, (city, date) in AREAS.items():
        urls = [t["visual"] for t in tiles if t["city"] == city and t["date"] == date]
        got = 0
        for url in urls:
            with rasterio.open(url) as src:
                utm, b = src.crs, src.bounds
                to_ll = Transformer.from_crs(utm, 4326, always_xy=True).transform
                to_utm = Transformer.from_crs(4326, utm, always_xy=True).transform
                from_ll = Transformer.from_crs(4326, utm, always_xy=True)
                held = []
                for n, m in ((k, v) for k, v in report.items() if k.startswith(key)):
                    cx, cy = from_ll.transform(*m["center_lonlat"])
                    half = SIZE * RES / 2 + 60
                    held.append(box(cx - half, cy - half, cx + half, cy + half))
                blds = [sh_transform(to_utm, g) for g, _ in overture(sh_transform(to_ll, box(*b)).bounds)]
                tree = STRtree(blds)
                cells = [(x, y) for x in np.arange(b.left, b.right - SIDE, SIDE)
                         for y in np.arange(b.bottom, b.top - SIDE, SIDE)]
                random.shuffle(cells)
                with WarpedVRT(src, crs=utm) as v:
                    for x, y in cells:
                        if got >= 350 // len(urls) * (urls.index(url) + 1):
                            break
                        cell = box(x, y, x + SIDE, y + SIDE)
                        if any(cell.intersects(h) for h in held):
                            continue
                        idx = tree.query(cell)
                        polys = [blds[i].intersection(cell) for i in idx]
                        if sum(p.area for p in polys) / cell.area < 0.12:
                            continue
                        win = rasterio.windows.from_bounds(x, y, x + SIDE, y + SIDE, transform=v.transform)
                        img = v.read([1, 2, 3], window=win, out_shape=(3, TILE, TILE), resampling=Resampling.cubic)
                        if (img.sum(0) == 0).mean() > 0.01:
                            continue
                        tf = rasterio.transform.from_origin(x, y + SIDE, RES, RES)
                        mask = features.rasterize([(p, 1) for p in polys if not p.is_empty],
                                                  out_shape=(TILE, TILE), transform=tf)
                        data.append((img.astype(np.uint8), mask))
                        got += 1
        print(city, "training windows", got, flush=True)
    return data


def batch_of(items):
    xs, ys = [], []
    for img, mask in items:
        k, flip = random.randrange(4), random.random() < 0.5
        x, y = np.rot90(img, k, (1, 2)), np.rot90(mask, k)
        if flip:
            x, y = x[:, :, ::-1], y[:, ::-1]
        x = np.clip(x.astype(np.float32) / 255 * random.uniform(0.85, 1.15) + random.uniform(-0.06, 0.06), 0, 1)
        xs.append((x - MEAN) / STD)
        ys.append(y.copy())
    return (torch.from_numpy(np.stack(xs).astype(np.float32)).cuda(),
            torch.from_numpy(np.stack(ys).astype(np.float32))[:, None].cuda())


def evaluate(model):
    res = {}
    for name, m in report.items():
        z = np.load(f"{OUT}/{name}_masks.npz")
        truth = z["truth"]
        img = np.array(__import__("PIL.Image").Image.open(f"{OUT}/{name}_image.png")).transpose(2, 0, 1)
        pred = predict(model, img)
        tp, fp, fn = (pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()
        res[name] = {"iou": round(float(tp / (tp + fp + fn)), 3), "f1": round(float(2 * tp / (2 * tp + fp + fn)), 3),
                     "precision": round(float(tp / (tp + fp)), 3), "recall": round(float(tp / (tp + fn)), 3),
                     "base_iou": m["iou"], "reference": m["reference"],
                     "detected": sum(1 for g, _ in features.shapes(pred.astype(np.uint8), mask=pred,
                                     transform=rasterio.transform.from_origin(0, SIZE * RES, RES, RES))
                                     if shape(g).area > 20)}
        np.savez_compressed(f"{OUT}/{name}_masks_ft.npz", pred=pred, truth=truth)
        print(name, res[name], flush=True)
    return res


def main():
    data = windows()
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(RUNS / "best.pt", map_location="cpu", weights_only=True))
    model.cuda()
    epochs, bs = 10, 4
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(data) // bs))
    scaler = torch.amp.GradScaler("cuda")
    for ep in range(epochs):
        model.train()
        random.shuffle(data)
        total = 0
        for i in range(0, len(data) - bs + 1, bs):
            x, y = batch_of(data[i:i + bs])
            opt.zero_grad()
            with torch.autocast("cuda"):
                out = model(x)
                p = torch.sigmoid(out.float())
                dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y) + dice
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
            total += loss.item()
        print("epoch", ep + 1, "loss", round(total / (len(data) // bs), 3), flush=True)
    torch.save(model.state_dict(), r"D:\geoai\maxar\maxar_finetuned.pt")
    model.eval()
    json.dump(evaluate(model), open(f"{OUT}/report_ft.json", "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
