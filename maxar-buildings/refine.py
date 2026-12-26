"""Turn raw masks into clean building polygons: drop trees and pools, square the corners, export GeoPackage."""
import json

import cv2
import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio import features
from shapely.affinity import rotate
from shapely.geometry import Polygon

OUT = r"D:\geoai\maxar\out"
RES, SIZE = 0.3, 1536
SIDE = SIZE * RES


def vegetation_or_water(rgb):
    r, g, b = [rgb[..., i].astype(np.float32) for i in range(3)]
    total = r + g + b + 1
    veg = ((2 * g - r - b) / total > 0.06) & (g > r)
    pool = (b > r * 1.25) & (g > r * 1.15) & (b > 90)
    return veg | pool


def ring_square(ring):
    """Snap the edges of a simplified ring (pixel coords) to its dominant direction and the perpendicular."""
    p = np.asarray(ring, np.float64)
    e = np.roll(p, -1, axis=0) - p
    length = np.hypot(e[:, 0], e[:, 1])
    if len(p) < 4 or length.sum() == 0:
        return p
    ang = np.arctan2(e[:, 1], e[:, 0])
    theta = np.angle(np.sum(length ** 2 * np.exp(4j * ang))) / 4
    c, s = np.cos(-theta), np.sin(-theta)
    R = np.array([[c, -s], [s, c]])
    q = p @ R.T
    lines = []                                     # (axis, value, weight): axis 0 = horizontal
    for i in range(len(q)):
        a, b = q[i], q[(i + 1) % len(q)]
        d = b - a
        axis = 0 if abs(d[0]) >= abs(d[1]) else 1
        val = (a[1] + b[1]) / 2 if axis == 0 else (a[0] + b[0]) / 2
        w = np.hypot(*d) + 1e-6
        if lines and lines[-1][0] == axis and abs(lines[-1][1] - val) < 5:
            v0, w0 = lines[-1][1], lines[-1][2]
            lines[-1] = [axis, (v0 * w0 + val * w) / (w0 + w), w0 + w, lines[-1][3], b]
        else:
            lines.append([axis, val, w, a, b])
    if len(lines) < 4:
        return p
    pts = []
    for i, cur in enumerate(lines):
        nxt = lines[(i + 1) % len(lines)]
        if cur[0] != nxt[0]:
            h, v = (cur, nxt) if cur[0] == 0 else (nxt, cur)
            pts.append((v[1], h[1]))
        else:                                      # parallel neighbours: join with a short perpendicular step
            end = cur[4]
            if cur[0] == 0:
                pts += [(end[0], cur[1]), (end[0], nxt[1])]
            else:
                pts += [(cur[1], end[1]), (nxt[1], end[1])]
    return np.asarray(pts) @ R


def square(poly):
    simple = poly.simplify(3.0)                    # 3 px = 0.9 m
    if simple.geom_type != "Polygon" or len(simple.exterior.coords) < 5:
        return simple
    ext = ring_square(simple.exterior.coords[:-1])
    holes = [ring_square(r.coords[:-1]) for r in simple.interiors if Polygon(r).area > 120]
    out = Polygon(ext, [h for h in holes if len(h) >= 3])
    if not out.is_valid:
        return simple
    inter = out.intersection(poly).area
    return out if inter / (out.area + poly.area - inter) >= 0.75 else simple


def rings(poly):
    return [np.round(np.asarray(r.coords) * 16).astype(np.int32) for r in [poly.exterior, *poly.interiors]]


def burn(polys):
    m = np.zeros((SIZE, SIZE), np.uint8)
    for p in polys:
        cv2.fillPoly(m, rings(p), 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def refine(mask, rgb):
    bad = vegetation_or_water(rgb)
    kept, dropped = [], 0
    for geom, _ in features.shapes(mask.astype(np.uint8), mask=mask):
        raw = Polygon(geom["coordinates"][0], geom["coordinates"][1:]).buffer(0)
        if raw.geom_type != "Polygon" or raw.area < 20 / RES ** 2:
            continue
        inside = burn([raw])
        if bad[inside].mean() > 0.45:
            dropped += 1
            continue
        kept.append(square(raw))
    return kept, dropped


def window_origin(name, info, tiles):
    """The test windows were cut on a 0.75-side grid of each COG, so the exact origin can be recovered."""
    city = "Marrakech" if name.startswith("marrakech") else "St Petersburg FL"
    date = "2023-03-28" if city == "Marrakech" else "2024-06-03"
    best = None
    for url in [t["visual"] for t in tiles if t["city"] == city and t["date"] == date]:
        with rasterio.open(url) as src:
            crs, b = src.crs, src.bounds
        cx, cy = Transformer.from_crs(4326, crs, always_xy=True).transform(*info["center_lonlat"])
        x = b.left + round((cx - SIDE / 2 - b.left) / (SIDE * 0.75)) * SIDE * 0.75
        y = b.bottom + round((cy - SIDE / 2 - b.bottom) / (SIDE * 0.75)) * SIDE * 0.75
        err = np.hypot(cx - SIDE / 2 - x, cy - SIDE / 2 - y)
        inside = b.left <= x and x + SIDE <= b.right and b.bottom <= y and y + SIDE <= b.top
        if inside and (best is None or err < best[0]):
            best = (err, x, y, crs)
    assert best and best[0] < 2.0, (name, best)
    return best[1], best[2], best[3]


def scores(pred, truth):
    tp, fp, fn = (pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()
    return {"iou": float(tp / (tp + fp + fn)), "f1": float(2 * tp / (2 * tp + fp + fn)),
            "precision": float(tp / (tp + fp)), "recall": float(tp / (tp + fn))}


def main():
    tiles = json.load(open(r"D:\geoai\maxar\tiles2.json"))
    ft = json.load(open(f"{OUT}/report_ft.json"))
    report = {}
    for name, info in ft.items():
        rgb = np.array(Image.open(f"{OUT}/{name}_image.png").convert("RGB"))
        z = np.load(f"{OUT}/{name}_masks_ft.npz")
        polys, dropped = refine(z["pred"], rgb)
        mask = burn(polys)
        m = {k: round(v, 3) for k, v in scores(mask, z["truth"]).items()}
        m.update(raw_iou=round(scores(z["pred"], z["truth"])["iou"], 3), buildings=len(polys), dropped=dropped)
        report[name] = m
        print(name, m, flush=True)
        x, y, crs = window_origin(name, json.load(open(f"{OUT}/report.json"))[name], tiles)
        geo = [Polygon([(x + px * RES, y + SIDE - py * RES) for px, py in p.exterior.coords],
                       [[(x + px * RES, y + SIDE - py * RES) for px, py in r.coords] for r in p.interiors])
               for p in polys]
        gdf = gpd.GeoDataFrame({"area_m2": [round(g.area, 1) for g in geo]}, geometry=geo, crs=crs.to_string())
        gdf.to_file(f"{OUT}/{name}_buildings.gpkg", driver="GPKG", layer="buildings")
        np.savez_compressed(f"{OUT}/{name}_masks_ref.npz", pred=mask, truth=z["truth"])
        import pickle
        with open(f"{OUT}/{name}_polys.pkl", "wb") as f:
            pickle.dump(polys, f)
    json.dump(report, open(f"{OUT}/report_refined.json", "w"), indent=1)


if __name__ == "__main__":
    main()
