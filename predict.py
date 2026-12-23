"""Sliding-window inference on a large GeoTIFF. Writes a building mask GeoTIFF and a GeoPackage."""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import torch
from rasterio.features import shapes
from rasterio.windows import Window
from shapely.geometry import shape

from common import RUNS, build_model

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def starts(size, tile, step):
    s = list(range(0, max(size - tile, 0) + 1, step))
    if s[-1] + tile < size:
        s.append(size - tile)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", type=Path, default=RUNS / "predictions")
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=128)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(RUNS / "best.pt", map_location="cpu", weights_only=True))
    model.cuda().eval()

    with rasterio.open(args.image) as src:
        h, w, t = src.height, src.width, args.tile
        prob = np.zeros((h, w), np.float32)
        count = np.zeros((h, w), np.float32)
        for y in starts(h, t, t - args.overlap):
            for x in starts(w, t, t - args.overlap):
                a = src.read([1, 2, 3], window=Window(x, y, t, t), boundless=True, fill_value=0)
                a = (a.astype(np.float32) / 255.0 - MEAN) / STD
                with torch.no_grad(), torch.autocast("cuda"):
                    p = torch.sigmoid(model(torch.from_numpy(a)[None].cuda()))[0, 0]
                p = p.float().cpu().numpy()
                hh, ww = min(t, h - y), min(t, w - x)
                prob[y:y + hh, x:x + ww] += p[:hh, :ww]
                count[y:y + hh, x:x + ww] += 1
        mask = ((prob / count) > 0.5).astype(np.uint8)
        profile = src.profile.copy()
        profile.update(driver="GTiff", count=1, dtype="uint8", compress="deflate", nodata=None)
        profile.pop("photometric", None)
        transform, crs = src.transform, src.crs

    tif = args.out / f"{args.image.stem}_buildings.tif"
    with rasterio.open(tif, "w", **profile) as dst:
        dst.write(mask, 1)
    geoms = [shape(g) for g, v in shapes(mask, mask=mask.astype(bool), transform=transform) if v == 1]
    gpkg = args.out / f"{args.image.stem}_buildings.gpkg"
    if geoms:
        gpd.GeoDataFrame(geometry=geoms, crs=crs).to_file(gpkg, driver="GPKG")
    print(f"mask: {tif}\npolygons: {len(geoms)} -> {gpkg if geoms else 'none'}")
    if crs is None:
        print("WARNING: input has no CRS, so the outputs are not georeferenced.")


if __name__ == "__main__":
    main()
