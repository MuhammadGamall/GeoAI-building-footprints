"""Use cases built on the yearly land-cover maps and composites.

0. Relative radiometric normalisation: each year's bands are scaled to a reference year using
   pseudo-invariant pixels (built or open land in every year), so sensor and processing drift
   between years is not mistaken for change on the ground.
1. Greenery: area with annual-median NDVI >= NDVI_GREEN, plus the model's vegetation class.
2. New urban development: pixels open land in the first two years that became built and stayed
   built to the latest year; each patch gets the first year it became (and stayed) built.
3. Earthworks / construction activity: strong year-to-year spectral change on open land
   (grading, excavation, new foundations, dumping), flagged per year pair, robust threshold.
"""
import json

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from scipy import ndimage
from shapely.geometry import shape

from . import config

MIN_HA = 0.5             # minimum mapping unit for new development
MIN_HA_EARTHWORKS = 1.0  # earthworks patches are noisier, so a larger unit
NDVI_GREEN = 0.25        # annual-median NDVI above which a 10 m pixel counts as green (arid city)
MAD_K = 5                # change threshold = median + MAD_K x MAD of the year pair
OPEN, BUILT, VEG, WATER = 0, 1, 2, 3


def years_available():
    return [y for y in config.YEARS if (config.OUT / "landcover" / f"lc_{y}.tif").exists()]


def read(path, band=1):
    with rasterio.open(path) as src:
        return src.read(band), src.profile


def raw_bands(y):
    with rasterio.open(config.WORK / "s2" / f"s2_{y}.tif") as src:
        return src.read().astype(np.float32) / 10000.0


def polygons(mask, value_raster, prof, name, min_ha=MIN_HA):
    """Patches of `mask` >= min_ha, attribute = median of value_raster in the patch."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return gpd.GeoDataFrame({name: [], "area_ha": []}, geometry=[], crs=prof["crs"])
    size = np.bincount(lab.ravel())
    keep = size >= min_ha * 10000 / config.RES ** 2
    keep[0] = False
    lab = np.where(keep[lab], lab, 0).astype(np.int32)
    rows = [{"id": int(v), "geometry": shape(g)}
            for g, v in features.shapes(lab, mask=lab > 0, transform=prof["transform"])]
    gdf = gpd.GeoDataFrame(rows, crs=prof["crs"]).dissolve("id").reset_index()
    gdf[name] = np.round(ndimage.median(value_raster, lab, gdf["id"].values)).astype(int)
    gdf["area_ha"] = (gdf.area / 1e4).round(2)
    gdf["geometry"] = gdf.simplify(config.RES / 2)
    return gdf.drop(columns="id")


def main():
    yrs = years_available()
    lc = {y: read(config.OUT / "landcover" / f"lc_{y}.tif")[0] for y in yrs}
    prof = read(config.OUT / "landcover" / f"lc_{yrs[0]}.tif")[1]
    out = config.OUT / "change"
    out.mkdir(parents=True, exist_ok=True)
    px = config.RES ** 2 / 1e4
    stats = {"years": yrs, "pixel_ha": px, "greenery_ndvi_threshold": NDVI_GREEN}

    # 0. pseudo-invariant pixels and per-year, per-band gains towards the reference year
    pif = np.logical_and.reduce([lc[y] == BUILT for y in yrs]) | np.logical_and.reduce([lc[y] == OPEN for y in yrs])
    ref_year = yrs[len(yrs) // 2]
    ref_med = np.array([np.median(b[pif]) for b in raw_bands(ref_year)])
    gains = {}
    for y in yrs:
        gains[y] = ref_med / np.array([np.median(b[pif]) for b in raw_bands(y)])
    stats["normalisation"] = {"reference_year": ref_year, "pif_pixels": int(pif.sum()),
                              "gains": {y: [round(float(g), 4) for g in gains[y]] for y in yrs}}

    def bands(y):
        return raw_bands(y) * gains[y][:, None, None]

    # 1. greenery. Esri's labels put most of Riyadh's scattered trees and gardens inside "built",
    # so the model's vegetation class undercounts them; NDVI on the annual median is the main measure.
    for k in ("greenery_ha", "veg_class_ha", "ndvi_mean", "built_ha"):
        stats[k] = {}
    with rasterio.open(out / "greenery.tif", "w", **(prof | {"count": len(yrs), "dtype": "uint8", "nodata": 255})) as gdst:
        for i, y in enumerate(yrs):
            v = lc[y] != 255
            b = bands(y)
            nd = (b[3] - b[2]) / np.maximum(b[3] + b[2], 1e-6)
            ok = b.sum(0) > 0
            green = v & ok & (nd >= NDVI_GREEN)
            gdst.write(np.where(v, green, 255).astype(np.uint8), i + 1)
            stats["greenery_ha"][y] = round(float(green.sum()) * px, 1)
            stats["veg_class_ha"][y] = round(float((lc[y] == VEG).sum()) * px, 1)
            stats["built_ha"][y] = round(float((lc[y] == BUILT).sum()) * px, 1)
            stats["ndvi_mean"][y] = round(float(nd[ok & v].mean()), 4)

    # 2. new development: open in the first two years, built in year y and every later year
    first_open = (lc[yrs[0]] == OPEN) & (lc[yrs[1]] == OPEN)
    stack = np.stack([lc[y] == BUILT for y in yrs])
    stays = np.flip(np.logical_and.accumulate(np.flip(stack, 0), 0), 0)   # built from y to the end
    since = np.where(stays.any(0), np.argmax(stays, 0), -1)
    first_year = np.where(since >= 0, np.array(yrs)[np.clip(since, 0, None)], 0)
    newdev = first_open & (since >= 2)          # became built after the two baseline years
    newdev &= stack[-2] | (first_year < yrs[-1])  # the last year alone is not enough evidence
    nd_poly = polygons(newdev, first_year, prof, "first_year")
    nd_poly.to_file(out / "new_development.gpkg", driver="GPKG")
    stats["new_development"] = {"patches": len(nd_poly), "area_ha": round(float(nd_poly.area_ha.sum()), 1),
                                "by_year_ha": nd_poly.groupby("first_year").area_ha.sum().round(1).to_dict()}

    # 3. earthworks: normalised change magnitude on open land, robust per-pair threshold
    prev = bands(yrs[0])
    activity_year = np.zeros(prev.shape[1:], np.int16)
    stats["earthworks_threshold"] = {}
    for a, b in zip(yrs[:-1], yrs[1:]):
        cur = bands(b)
        mag = np.sqrt(((cur - prev) ** 2).sum(0))
        ok = (lc[a] != 255) & (lc[b] != 255) & (lc[a] != VEG) & (lc[b] != VEG) & (lc[a] != WATER)
        med = np.median(mag[ok])
        mad = np.median(np.abs(mag[ok] - med)) * 1.4826
        hot = ok & (mag > med + MAD_K * mad) & ((lc[a] == OPEN) | (lc[b] == OPEN))
        activity_year[hot & (activity_year == 0)] = b
        stats["earthworks_threshold"][f"{a}-{b}"] = round(float(med + MAD_K * mad), 4)
        prev = cur
    ew = polygons(activity_year > 0, activity_year, prof, "year", MIN_HA_EARTHWORKS)
    ew.to_file(out / "earthworks.gpkg", driver="GPKG")
    stats["earthworks"] = {"patches": len(ew), "area_ha": round(float(ew.area_ha.sum()), 1),
                           "by_year_ha": ew.groupby("year").area_ha.sum().round(1).to_dict()}

    # reference check: share of OSM construction sites touched by a detection
    osm = gpd.read_file(config.OUT / "vectors" / "osm_construction.gpkg").to_crs(prof["crs"])
    if len(osm):
        det = gpd.GeoSeries(list(nd_poly.geometry) + list(ew.geometry), crs=prof["crs"]).union_all()
        hit = osm.geometry.intersects(det)
        stats["osm_construction_check"] = {"osm_sites": int(len(osm)), "touched_by_detection": int(hit.sum()),
                                           "share": round(float(hit.mean()), 3)}
    with rasterio.open(out / "first_built_year.tif", "w", **(prof | {"dtype": "uint16", "nodata": 0})) as dst:
        dst.write(np.where(newdev, first_year, 0).astype(np.uint16), 1)
    (out / "city_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps({k: v for k, v in stats.items() if k != "normalisation"}, indent=1, default=str))
    print("gains", stats["normalisation"]["gains"])


if __name__ == "__main__":
    main()
