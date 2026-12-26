"""Irrigated farm mapping around Al-Kharj (Saudi Arabia) from Sentinel-2: yearly max NDVI and pivot circles."""
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import odc.stac
import planetary_computer
import pystac_client
from odc.geo.geobox import GeoBox
from odc.geo.geom import BoundingBox

OUT = Path(r"D:\geoai\farms\out")
BBOX = (47.10, 23.95, 47.45, 24.25)
YEARS = [2019, 2026]
RES = 10
NDVI_MIN = 0.45


def items_for(cat, year):
    found = cat.search(collections=["sentinel-2-l2a"], bbox=BBOX, datetime=f"{year}-01-01/{year}-12-31",
                       query={"eo:cloud_cover": {"lt": 10}}).item_collection()
    days = defaultdict(list)
    for it in found:
        days[it.datetime.date()].append(it)
    month = {}
    for d, its in days.items():
        score = (-len(its), np.mean([i.properties["eo:cloud_cover"] for i in its]))
        if d.month not in month or score < month[d.month][0]:
            month[d.month] = (score, its)
    return [i for _, its in month.values() for i in its]


def composite(cat, year, gbox):
    items = items_for(cat, year)
    ds = odc.stac.load(items, bands=["B02", "B03", "B04", "B08", "SCL"], geobox=gbox, groupby="solar_day",
                       resampling={"SCL": "nearest", "*": "bilinear"}, chunks={"x": 1024, "y": 1024}).compute()
    base = {}
    for it in items:
        k = str(it.datetime.date())
        base[k] = float(it.properties.get("s2:processing_baseline", "0"))
    valid = ~np.isin(ds.SCL.values, [0, 1, 3, 8, 9, 10])
    off = np.array([1000.0 if base.get(str(t)[:10], 5.0) >= 4.0 else 0.0 for t in ds.time.values],
                   np.float32)[:, None, None]

    def band(name):
        v = ds[name].values.astype(np.float32)
        v[(~valid) | (v <= 0)] = np.nan
        return np.clip(v - off, 1, None)

    red, nir = band("B04"), band("B08")
    ndvi = np.nanmax((nir - red) / (nir + red), axis=0)
    rgb = np.stack([np.nanmedian(red, axis=0), np.nanmedian(band("B03"), axis=0),
                    np.nanmedian(band("B02"), axis=0)], axis=-1)
    print(year, "dates", ds.sizes["time"], flush=True)
    return np.nan_to_num(ndvi), np.nan_to_num(rgb)


def circles(mask):
    """Centre pivots: Hough circles on the irrigated mask, kept when mostly filled and not overlapping."""
    soft = cv2.GaussianBlur(mask * 255, (5, 5), 1.2)
    found = cv2.HoughCircles(soft, cv2.HOUGH_GRADIENT, dp=1.2, minDist=28, param1=80, param2=12,
                             minRadius=14, maxRadius=60)
    if found is None:
        return []
    yy, xx = np.mgrid[:mask.shape[0], :mask.shape[1]]
    cand = []
    for x, y, r in found[0]:
        r_i = int(r) + 8
        x0, x1 = max(int(x) - r_i, 0), min(int(x) + r_i + 1, mask.shape[1])
        y0, y1 = max(int(y) - r_i, 0), min(int(y) + r_i + 1, mask.shape[0])
        d = np.hypot(xx[y0:y1, x0:x1] - x, yy[y0:y1, x0:x1] - y)
        sub = mask[y0:y1, x0:x1]
        inside = sub[d <= r - 1].mean()
        ring = sub[(d > r + 2) & (d <= r + 8)]
        outside = ring.mean() if ring.size else 0.0
        if inside >= 0.75 and outside <= 0.45:
            cand.append((float(inside - outside), float(x), float(y), float(r)))
    kept = []
    for _, x, y, r in sorted(cand, reverse=True):
        if all(np.hypot(x - a, y - b) > 0.85 * (r + c) for a, b, c in kept):
            kept.append((x, y, r))
    return kept


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                    modifier=planetary_computer.sign_inplace)
    from pyproj import Transformer
    t = Transformer.from_crs(4326, 32638, always_xy=True)
    xs, ys = t.transform([BBOX[0], BBOX[2], BBOX[0], BBOX[2]], [BBOX[1], BBOX[1], BBOX[3], BBOX[3]])
    gbox = GeoBox.from_bbox(BoundingBox(min(xs), min(ys), max(xs), max(ys), "EPSG:32638"), resolution=RES)
    stats = {}
    for year in YEARS:
        ndvi, rgb = composite(cat, year, gbox)
        mask = (ndvi > NDVI_MIN).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        found = circles(mask)
        stats[year] = {"irrigated_km2": round(float(mask.sum()) * RES * RES / 1e6, 1), "pivots": len(found),
                       "pivot_km2": round(sum(np.pi * (r * RES) ** 2 for _, _, r in found) / 1e6, 1),
                       "aoi_km2": round(mask.size * RES * RES / 1e6, 1)}
        np.savez_compressed(OUT / f"{year}.npz", ndvi=ndvi.astype(np.float32), rgb=rgb.astype(np.float32),
                            mask=mask, circles=np.array(found), transform=np.array(gbox.affine)[:6])
        print(year, stats[year], flush=True)
    json.dump(stats, open(OUT / "stats.json", "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
