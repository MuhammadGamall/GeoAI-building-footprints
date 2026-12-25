"""Per-district indicators: built-up, greenery, new development, earthworks, buildings and roads."""
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features

from . import config
from .change import BUILT, years_available


def main():
    d = gpd.read_file(config.WORK / "boundaries.gpkg", layer="districts").to_crs(config.CRS)
    d["district_id"] = np.arange(1, len(d) + 1)
    d["area_km2"] = (d.area / 1e6).round(3)
    yrs = years_available()
    with rasterio.open(config.OUT / "landcover" / f"lc_{yrs[0]}.tif") as src:
        prof = src.profile
    zone = features.rasterize(zip(d.geometry, d.district_id), out_shape=(prof["height"], prof["width"]),
                              transform=prof["transform"], fill=0, dtype="int32")
    n = len(d) + 1
    px_ha = config.RES ** 2 / 1e4
    valid_px = None
    green_src = rasterio.open(config.OUT / "change" / "greenery.tif")   # NDVI-based, one band per year
    for i, y in enumerate(yrs):
        with rasterio.open(config.OUT / "landcover" / f"lc_{y}.tif") as src:
            lc = src.read(1)
        if valid_px is None:
            valid_px = np.bincount(zone[lc != 255], minlength=n)
        green = green_src.read(i + 1)
        d[f"built_ha_{y}"] = (np.bincount(zone[lc == BUILT], minlength=n)[1:] * px_ha).round(1)
        d[f"green_ha_{y}"] = (np.bincount(zone[green == 1], minlength=n)[1:] * px_ha).round(1)
    green_src.close()
    a, b = yrs[0], yrs[-1]
    vp = np.maximum(valid_px[1:] * px_ha, 1e-6)
    d[f"built_pct_{b}"] = (d[f"built_ha_{b}"] / vp * 100).round(1)
    d[f"green_pct_{b}"] = (d[f"green_ha_{b}"] / vp * 100).round(2)
    d["green_change_ha"] = (d[f"green_ha_{b}"] - d[f"green_ha_{a}"]).round(1)

    for layer, col in (("new_development", "newdev_ha"), ("earthworks", "earthworks_ha")):
        g = gpd.read_file(config.OUT / "change" / f"{layer}.gpkg").to_crs(config.CRS)
        inter = gpd.overlay(g[["geometry"]], d[["district_id", "geometry"]], how="intersection")
        area = (inter.assign(ha=inter.area / 1e4).groupby("district_id").ha.sum())
        d[col] = d.district_id.map(area).fillna(0).round(1)

    vdir = config.OUT / "vectors"
    bld = gpd.read_parquet(vdir / "buildings.parquet").to_crs(config.CRS)
    bld["fp"] = bld.area
    cen = bld.copy(); cen["geometry"] = bld.representative_point()
    j = gpd.sjoin(cen[["fp", "geometry"]], d[["district_id", "geometry"]], predicate="within")
    agg = j.groupby("district_id").agg(buildings=("fp", "size"), footprint_m2=("fp", "sum"))
    d["buildings"] = d.district_id.map(agg.buildings).fillna(0).astype(int)
    d["building_cover_pct"] = (d.district_id.map(agg.footprint_m2).fillna(0) / (d.area) * 100).round(1)
    d["buildings_per_km2"] = (d.buildings / d.area_km2.clip(lower=1e-3)).round(0)

    roads = gpd.read_parquet(vdir / "roads.parquet").to_crs(config.CRS)
    # streets for vehicles only (Overture "road" also holds footways, paths, tracks, steps)
    roads = roads[roads["class"].isin(["motorway", "trunk", "primary", "secondary", "tertiary",
                                       "residential", "living_street", "unclassified", "service"])]
    ri = gpd.overlay(roads[["class", "geometry"]], d[["district_id", "geometry"]], how="intersection",
                     keep_geom_type=True)
    d["road_km"] = d.district_id.map(ri.assign(km=ri.length / 1000).groupby("district_id").km.sum()).fillna(0).round(1)
    d["road_km_per_km2"] = (d.road_km / d.area_km2.clip(lower=1e-3)).round(1)

    out = config.OUT / "districts"
    out.mkdir(parents=True, exist_ok=True)
    d.to_file(out / "districts_indicators.gpkg", driver="GPKG")
    d.drop(columns="geometry").to_csv(out / "districts_indicators.csv", index=False, encoding="utf-8-sig")
    city = {"districts": len(d), "buildings": int(len(bld)), "road_km": round(float(roads.length.sum() / 1000), 0)}
    pd.Series(city).to_json(out / "city_vectors.json")
    cols = ["name_en", f"built_pct_{b}", f"green_pct_{b}", "newdev_ha", "buildings", "road_km"]
    print(d.sort_values("newdev_ha", ascending=False)[cols].head(10).to_string(index=False))
    print(city)


if __name__ == "__main__":
    main()
