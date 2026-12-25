"""Small, web-ready exports for the map viewer (web/data). Rasters are warped to Web Mercator so they
drop onto the map as plain image overlays; vectors are simplified GeoJSON in WGS84."""
import json

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds

from . import config
from .change import years_available

WEB_RES = 20  # metres per pixel in the exported images
LC_RGBA = {0: (0, 0, 0, 0), 1: (239, 83, 80, 200), 2: (67, 160, 71, 220), 3: (30, 136, 229, 220)}


def warp(src_path, bands, resampling, dst_crs="EPSG:3857"):
    with rasterio.open(src_path) as src:
        tr, w, h = calculate_default_transform(src.crs, dst_crs, src.width, src.height, *src.bounds,
                                               resolution=WEB_RES)
        out = np.zeros((len(bands), h, w), dtype=src.dtypes[0])
        for i, b in enumerate(bands):
            reproject(rasterio.band(src, b), out[i], src_transform=src.transform, src_crs=src.crs,
                      dst_transform=tr, dst_crs=dst_crs, resampling=resampling,
                      src_nodata=src.nodata, dst_nodata=src.nodata if src.nodata is not None else 0)
        left, top = tr.c, tr.f
        right, bottom = left + tr.a * w, top + tr.e * h
        lon0, lat0, lon1, lat1 = transform_bounds(dst_crs, "EPSG:4326", left, bottom, right, top)
    corners = [[lon0, lat1], [lon1, lat1], [lon1, lat0], [lon0, lat0]]  # TL, TR, BR, BL
    return out, corners


def main():
    yrs = years_available()
    web = config.WEB_DATA
    meta = {"years": yrs, "images": {}}
    # one shared stretch for every year so colours are comparable over time
    ref, _ = warp(config.WORK / "s2" / f"s2_{yrs[-2]}.tif", [3, 2, 1], Resampling.average)
    lo = [np.percentile(b[b > 0], 1) for b in ref]
    hi = [np.percentile(b[b > 0], 99.5) for b in ref]
    for y in yrs:
        rgb, corners = warp(config.WORK / "s2" / f"s2_{y}.tif", [3, 2, 1], Resampling.average)
        img = np.stack([np.clip((b.astype(np.float32) - l) / (h - l), 0, 1) ** 0.8 for b, l, h in zip(rgb, lo, hi)])
        img = (img * 255).astype(np.uint8).transpose(1, 2, 0)
        img[(rgb == 0).all(0)] = (13, 17, 23)   # no-data -> page background (JPEG has no alpha)
        Image.fromarray(img).save(web / f"s2_{y}.jpg", quality=80, optimize=True)
        lc, _ = warp(config.OUT / "landcover" / f"lc_{y}.tif", [1], Resampling.nearest)
        rgba = np.zeros(lc[0].shape + (4,), np.uint8)
        for k, c in LC_RGBA.items():
            rgba[lc[0] == k] = c
        Image.fromarray(rgba, "RGBA").save(web / f"lc_{y}.png", optimize=True)
        meta["images"][y] = corners
        print("exported", y, flush=True)

    def gj(path, name, cols, tol=0):
        g = gpd.read_file(path) if str(path).endswith(".gpkg") else gpd.read_parquet(path)
        g = g.to_crs(config.CRS)
        if tol:
            g["geometry"] = g.simplify(tol)
        g = g[cols + ["geometry"]].to_crs("EPSG:4326")
        g.to_file(web / f"{name}.geojson", driver="GeoJSON", COORDINATE_PRECISION=5)
        return len(g)

    meta["counts"] = {
        "new_development": gj(config.OUT / "change" / "new_development.gpkg", "new_development", ["first_year", "area_ha"], 10),
        "earthworks": gj(config.OUT / "change" / "earthworks.gpkg", "earthworks", ["year", "area_ha"], 10),
        "osm_construction": gj(config.OUT / "vectors" / "osm_construction.gpkg", "osm_construction", ["name"], 5),
    }
    d = gpd.read_file(config.OUT / "districts" / "districts_indicators.gpkg")
    keep = [c for c in d.columns if c != "geometry"]
    gj(config.OUT / "districts" / "districts_indicators.gpkg", "districts", keep, 15)
    aoi = gpd.read_file(config.WORK / "boundaries.gpkg", layer="aoi").to_crs(config.CRS)
    aoi["geometry"] = aoi.simplify(20)
    aoi.to_crs("EPSG:4326").to_file(web / "aoi.geojson", driver="GeoJSON", COORDINATE_PRECISION=5)
    meta["city"] = json.loads((config.OUT / "change" / "city_stats.json").read_text())
    meta["city"]["vectors"] = json.loads((config.OUT / "districts" / "city_vectors.json").read_text())
    m = json.loads((config.OUT / "model" / "metrics.json").read_text())
    meta["model"] = {k: m[k] for k in ("split", "unet_vs_esri_2023_test_blocks", "baseline_esri2022_as_2023")}
    (web / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    sizes = {p.name: round(p.stat().st_size / 1e6, 2) for p in web.iterdir()}
    print("web data MB", round(sum(sizes.values()), 1), sizes)


if __name__ == "__main__":
    main()
