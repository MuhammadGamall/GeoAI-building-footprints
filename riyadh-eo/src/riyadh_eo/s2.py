"""Cloud-masked annual Sentinel-2 L2A median composites from Microsoft Planetary Computer.

Per year: pick up to S2_SCENES_PER_YEAR dates (the two least-cloudy per month), mask clouds,
shadows and no-data with the scene classification layer (SCL), harmonise processing baseline
04.00+ (the +1000 reflectance offset introduced in January 2022) and take the per-pixel median.
Output: one 6-band uint16 GeoTIFF per year, reflectance x 10000, 10 m, UTM 38N.
"""
import argparse
from collections import defaultdict

import geopandas as gpd
import numpy as np
import odc.stac
import planetary_computer
import pystac_client
import rasterio
import xarray as xr

from . import config

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
BAD_SCL = [0, 1, 3, 8, 9, 10]   # no data, saturated, cloud shadow, cloud medium/high, cirrus


def aoi_geometry():
    return gpd.read_file(config.WORK / "boundaries.gpkg", layer="aoi").geometry.iloc[0]


def select_items(year, geom):
    cat = pystac_client.Client.open(STAC, modifier=planetary_computer.sign_inplace)
    items = cat.search(collections=[config.S2_COLLECTION], intersects=geom.__geo_interface__,
                       datetime=f"{year}-01-01/{year}-12-31",
                       query={"eo:cloud_cover": {"lt": config.S2_MAX_CLOUD}}).item_collection()
    by_date = defaultdict(list)
    for it in items:
        by_date[it.datetime.date()].append(it)
    # rank dates by mean scene cloud, keep the best two per month
    per_month = defaultdict(list)
    for d, its in by_date.items():
        per_month[d.month].append((np.mean([i.properties["eo:cloud_cover"] for i in its]), d))
    keep = set()
    for m, lst in per_month.items():
        keep.update(d for _, d in sorted(lst)[: max(1, config.S2_SCENES_PER_YEAR // 12)])
    chosen = [it for d in sorted(keep) for it in by_date[d]]
    return chosen, len(keep)


def _median(items, gbox):
    """Lazy median composite of `items` on one geobox (a strip of the city grid)."""
    items = [planetary_computer.sign(i) for i in items]      # fresh SAS token for this strip
    ds = odc.stac.load(items, bands=config.S2_BANDS + ["SCL"], geobox=gbox, groupby="solar_day",
                       chunks={"x": 512, "y": 512}, resampling={"SCL": "nearest", "*": "bilinear"})
    base = defaultdict(float)
    for it in items:
        k = np.datetime64(it.datetime.date())
        base[k] = max(base[k], float(it.properties.get("s2:processing_baseline", "0")))
    offset = xr.DataArray([1000.0 if base[np.datetime64(str(t)[:10])] >= 4.0 else 0.0 for t in ds.time.values],
                          dims="time", coords={"time": ds.time})
    valid = ~ds.SCL.isin(BAD_SCL)
    bands = []
    for b in config.S2_BANDS:
        v = ds[b].astype("float32")
        v = v.where(valid & (v > 0)) - offset
        bands.append(v.clip(min=1).median("time", skipna=True))
    return xr.concat(bands, dim="band"), valid.sum("time").astype("uint8")


def composite(year, geom, strips=4):
    """Median composite for one year, computed strip by strip.

    Planetary Computer SAS tokens expire after about an hour and a whole year takes longer, so each
    strip is re-signed and computed on its own (each strip takes well under the token lifetime).
    """
    import dask
    items, n_dates = select_items(year, geom)
    if not items:
        raise RuntimeError(f"no scenes for {year}")
    gbox = odc.stac.load(items[:1], bands=["B02"], crs=config.CRS, resolution=config.RES,
                         geopolygon=geom, chunks={}).odc.geobox
    h, w = gbox.shape
    img = np.zeros((len(config.S2_BANDS), h, w), np.uint16)
    cnt = np.zeros((h, w), np.uint8)
    edges = np.linspace(0, h, strips + 1).astype(int)
    for r0, r1 in zip(edges[:-1], edges[1:]):
        for attempt in range(3):
            try:
                med, c = _median(items, gbox[r0:r1, :])
                med, c = dask.compute(med, c)
                break
            except Exception as e:  # a cached token can still expire mid-strip: drop it and retry
                print(f"  {year} rows {r0}-{r1} attempt {attempt + 1} failed: {type(e).__name__}", flush=True)
                planetary_computer.sas.TOKEN_CACHE.clear()
                if attempt == 2:
                    raise
        img[:, r0:r1] = np.nan_to_num(med.values).round().clip(0, 65535).astype(np.uint16)
        cnt[r0:r1] = c.values
        print(f"  {year} rows {r0}-{r1} done", flush=True)
    return img, cnt, gbox, n_dates


def main():
    import dask
    # the median needs every date of a chunk in memory at once: cap parallel chunks to bound RAM
    dask.config.set(scheduler="threads", num_workers=8)
    import os
    os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")     # ride out transient blob-storage errors
    os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "3")
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="*", default=config.YEARS)
    a = ap.parse_args()
    geom = aoi_geometry()
    d = config.WORK / "s2"
    d.mkdir(exist_ok=True)
    for y in a.years:
        path = d / f"s2_{y}.tif"
        if path.exists():
            print(y, "exists, skipped")
            continue
        print(y, "computing...", flush=True)
        img, cnt, gbox, n = composite(y, geom)
        prof = {"driver": "GTiff", "height": img.shape[1], "width": img.shape[2], "count": img.shape[0],
                "dtype": "uint16", "crs": config.CRS, "transform": gbox.affine, "nodata": 0,
                "compress": "deflate", "predictor": 2, "tiled": True, "BIGTIFF": "IF_SAFER"}
        with rasterio.open(path, "w", **prof) as dst:
            dst.write(img)
            dst.descriptions = tuple(config.S2_BANDS)
        with rasterio.open(d / f"s2_{y}_count.tif", "w", **(prof | {"count": 1, "dtype": "uint8", "predictor": 1})) as dst:
            dst.write(cnt, 1)
        print(y, "saved", path.name, "shape", img.shape, f"{n} dates, median valid obs", int(np.median(cnt)), flush=True)

if __name__ == "__main__":
    main()
