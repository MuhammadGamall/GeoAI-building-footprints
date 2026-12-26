"""Building detection on Maxar Open Data (CC BY-NC 4.0) with the WHU-trained EfficientNet-B4 U-Net."""
import json
import os
import sys
from collections import Counter

os.environ["GEOAI_RUN"] = "runs_b4"
os.environ["GEOAI_ENCODER"] = "efficientnet-b4"
sys.path.insert(0, r"D:\geoai\code")

import duckdb
import numpy as np
import rasterio
import torch
from PIL import Image, ImageDraw
from rasterio import features
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from shapely import STRtree, wkb
from shapely.geometry import box, shape
from shapely.ops import transform as sh_transform
from pyproj import Transformer

from common import RUNS, build_model
from improve import tta_prob

OUT = r"D:\geoai\maxar\out"
RELEASE = "2026-12-16.0"
RES, SIZE, TILE = 0.3, 1536, 512
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
AREAS = {"marrakech": ("Marrakech", "2023-03-28"), "stpete": ("St Petersburg FL", "2024-06-03")}


def overture(bounds):
    x0, y0, x1, y1 = bounds
    con = duckdb.connect()
    for ext in ("httpfs", "spatial"):
        con.install_extension(ext)
        con.load_extension(ext)
    con.execute("SET s3_region='us-west-2'; SET s3_url_style='path';")
    rows = con.execute(f"""SELECT ST_AsWKB(geometry), sources[1].dataset FROM read_parquet(
        's3://overturemaps-us-west-2/release/{RELEASE}/theme=buildings/type=building/*', hive_partitioning=1)
        WHERE bbox.xmin < {x1} AND bbox.xmax > {x0} AND bbox.ymin < {y1} AND bbox.ymax > {y0}""").fetchall()
    return [(wkb.loads(bytes(g)), s) for g, s in rows]


def predict(model, img):
    a = (img.astype(np.float32) / 255.0 - MEAN) / STD
    prob = np.zeros((SIZE, SIZE), np.float32)
    weight = np.zeros_like(prob)
    ramp = np.minimum(np.arange(1, TILE + 1), np.arange(TILE, 0, -1)).astype(np.float32)
    w = np.outer(ramp, ramp) / ramp.max() ** 2
    starts = list(range(0, SIZE - TILE + 1, 256))
    with torch.no_grad(), torch.autocast("cuda"):
        for y in starts:
            for x in starts:
                t = torch.from_numpy(a[:, y:y + TILE, x:x + TILE].copy())[None].cuda()
                p = tta_prob(model, t)[0, 0].float().cpu().numpy()
                prob[y:y + TILE, x:x + TILE] += p * w
                weight[y:y + TILE, x:x + TILE] += w
    return (prob / weight) > 0.5


def objects(mask_polys, truth_polys):
    if not mask_polys or not truth_polys:
        return 0
    tree, used, hits = STRtree(truth_polys), set(), 0
    for p in mask_polys:
        for j in tree.query(p):
            t = truth_polys[j]
            inter = p.intersection(t).area
            if j not in used and inter / (p.area + t.area - inter) >= 0.5:
                used.add(j)
                hits += 1
                break
    return hits


def main():
    os.makedirs(OUT, exist_ok=True)
    tiles = json.load(open(r"D:\geoai\maxar\tiles2.json"))
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(RUNS / "best.pt", map_location="cpu", weights_only=True))
    model.cuda().eval()
    report = {}
    for key, (city, date) in AREAS.items():
        cands = []
        for url in [t["visual"] for t in tiles if t["city"] == city and t["date"] == date]:
            with rasterio.open(url) as src:
                utm = src.crs
                vrt_small = src.read(out_shape=(3, 512, 512))
                to_ll = Transformer.from_crs(utm, 4326, always_xy=True).transform
                to_utm = Transformer.from_crs(4326, utm, always_xy=True).transform
                ll = sh_transform(to_ll, box(*src.bounds)).bounds
                blds = [(sh_transform(to_utm, g), s) for g, s in overture(ll)]
                tree = STRtree([g for g, _ in blds]) if blds else None
                b, side = src.bounds, SIZE * RES
                px = (b.right - b.left) / 512
                for x in np.arange(b.left, b.right - side, side * 0.75):
                    for y in np.arange(b.bottom, b.top - side, side * 0.75):
                        c0, c1 = int((x - b.left) / px), int((x + side - b.left) / px)
                        r0, r1 = int((b.top - y - side) / px), int((b.top - y) / px)
                        if (vrt_small[:, r0:r1, c0:c1].sum(0) == 0).mean() > 0.001 or tree is None:
                            continue
                        cell = box(x, y, x + side, y + side)
                        idx = tree.query(cell)
                        cover = sum(blds[i][0].intersection(cell).area for i in idx) / cell.area
                        if 0.18 <= cover <= 0.40 and len(idx) >= 80:
                            cands.append((len(idx), url, x, y, [blds[i] for i in idx], utm))
        cands.sort(key=lambda c: -c[0])
        chosen = []
        for c in cands:
            if all(abs(c[2] - d[2]) > 600 or abs(c[3] - d[3]) > 600 for d in chosen):
                chosen.append(c)
            if len(chosen) == 4:
                break
        print(city, "candidates", len(cands), "testing", len(chosen), flush=True)
        for n, (_, url, x, y, blds, utm) in enumerate(chosen):
            tf = rasterio.transform.from_origin(x, y + SIZE * RES, RES, RES)
            with rasterio.open(url) as src, WarpedVRT(src, crs=utm, transform=tf, width=SIZE, height=SIZE,
                                                      resampling=Resampling.cubic) as v:
                img = v.read([1, 2, 3])
            pred = predict(model, img)
            cell = box(x, y, x + SIZE * RES, y + SIZE * RES)
            truth_polys = [g.intersection(cell).buffer(0) for g, _ in blds]
            truth_polys = [g for g in truth_polys if g.area > 20]
            truth = features.rasterize([(g, 1) for g in truth_polys], out_shape=(SIZE, SIZE), transform=tf).astype(bool)
            tp, fp, fn = (pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()
            polys = [shape(g).simplify(0.6).buffer(0) for g, _ in
                     features.shapes(pred.astype(np.uint8), mask=pred, transform=tf)]
            polys = [p for p in polys if p.area > 20]
            hits = objects(polys, truth_polys)
            src_share = Counter(s for _, s in blds)
            m = {"iou": round(float(tp / (tp + fp + fn)), 3), "precision": round(float(tp / (tp + fp)), 3),
                 "recall": round(float(tp / (tp + fn)), 3), "detected": len(polys), "reference": len(truth_polys),
                 "matched": hits, "sources": dict(src_share)}
            ll = Transformer.from_crs(utm, 4326, always_xy=True).transform(x + SIZE * RES / 2, y + SIZE * RES / 2)
            m["center_lonlat"] = [round(ll[0], 5), round(ll[1], 5)]
            name = f"{key}_{n}"
            report[name] = m
            print(name, m, flush=True)
            rgb = img.transpose(1, 2, 0)
            Image.fromarray(rgb).save(f"{OUT}/{name}_image.png")
            np.savez_compressed(f"{OUT}/{name}_masks.npz", pred=pred, truth=truth)
            over = rgb.copy()
            over[pred] = (over[pred] * 0.55 + np.array([0, 229, 255]) * 0.45).astype(np.uint8)
            prev = Image.new("RGB", (1800, 900))
            prev.paste(Image.fromarray(rgb).resize((900, 900), Image.LANCZOS), (0, 0))
            prev.paste(Image.fromarray(over).resize((900, 900), Image.LANCZOS), (900, 0))
            prev.save(f"{OUT}/{name}_preview.jpg", quality=88)
    json.dump(report, open(f"{OUT}/report.json", "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
