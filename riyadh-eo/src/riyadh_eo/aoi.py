"""City boundary and districts from OpenStreetMap (ODbL), via the Overpass API."""
import json

import geopandas as gpd
import requests
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import linemerge, polygonize, unary_union

from . import config


def _overpass(query):
    r = requests.post(config.OVERPASS, data={"data": query}, timeout=600,
                      headers={"User-Agent": config.USER_AGENT})
    r.raise_for_status()
    return r.json()["elements"]


def _relation_polygon(rel):
    """Build a polygon from a relation returned with `out geom` (outer ways only)."""
    lines = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
             for m in rel.get("members", []) if m["type"] == "way" and m.get("role", "outer") in ("outer", "")
             and len(m.get("geometry", [])) > 1]
    polys = list(polygonize(linemerge(lines)))
    if not polys:  # rings that touch or share nodes: node the lines first, then rebuild
        polys = list(polygonize(unary_union(lines)))
    if not polys:  # tiny gaps between consecutive ways: snap endpoints closed
        merged = linemerge(lines)
        parts = list(getattr(merged, "geoms", [merged]))
        polys = [Polygon(list(p.coords) + [p.coords[0]]) for p in parts if len(p.coords) > 3]
        polys = [p.buffer(0) for p in polys if p.is_valid or p.buffer(0).area > 0]
    if not polys:
        return None
    geom = unary_union(polys)
    return geom if isinstance(geom, (Polygon, MultiPolygon)) else None


def _nominatim_polygon(osm_id):
    import time
    from shapely.geometry import shape
    time.sleep(1.1)  # Nominatim usage policy: max 1 request per second
    r = requests.get("https://nominatim.openstreetmap.org/lookup",
                     params={"osm_ids": f"R{osm_id}", "format": "json", "polygon_geojson": 1},
                     headers={"User-Agent": config.USER_AGENT}, timeout=60)
    js = r.json() if r.ok else []
    if not js or "geojson" not in js[0]:
        return None
    geom = shape(js[0]["geojson"])
    return geom if isinstance(geom, (Polygon, MultiPolygon)) else None


def fetch_boundaries():
    """Return (aoi, municipalities, districts) as GeoDataFrames in EPSG:4326."""
    s, w, n, e = config.SEARCH_BBOX[1], config.SEARCH_BBOX[0], config.SEARCH_BBOX[3], config.SEARCH_BBOX[2]
    els = _overpass(f"""[out:json][timeout:500];
rel(id:{config.GOVERNORATE_OSM_ID});map_to_area->.gov;
(rel["boundary"="administrative"]["admin_level"~"^(9|10)$"](area.gov)({s},{w},{n},{e}););
out geom;""")
    rows = []
    for rel in els:
        geom = _relation_polygon(rel)
        if geom is None:   # broken ring in the raw ways: fall back to Nominatim's assembled polygon
            geom = _nominatim_polygon(rel["id"])
        if geom is None:
            print("skipped relation", rel["id"])
            continue
        t = rel.get("tags", {})
        rows.append({"osm_id": rel["id"], "level": int(t.get("admin_level")),
                     "name_en": t.get("name:en") or t.get("name"), "name_ar": t.get("name:ar") or t.get("name"),
                     "geometry": geom})
    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    munis = gdf[gdf.level == 9].reset_index(drop=True)
    districts = gdf[gdf.level == 10].reset_index(drop=True)
    aoi = gpd.GeoDataFrame({"name": ["Riyadh city"]},
                           geometry=[unary_union(munis.geometry).buffer(0)], crs="EPSG:4326")
    # keep districts whose centre falls inside the city
    districts = districts[districts.representative_point().within(aoi.geometry.iloc[0])].reset_index(drop=True)
    return aoi, munis, districts


def main():
    out = config.WORK / "boundaries.gpkg"
    aoi, munis, districts = fetch_boundaries()
    aoi.to_file(out, layer="aoi", driver="GPKG")
    munis.to_file(out, layer="municipalities", driver="GPKG")
    districts.to_file(out, layer="districts", driver="GPKG")
    area = aoi.to_crs(config.CRS).area.iloc[0] / 1e6
    print(f"AOI {area:,.0f} km2, {len(munis)} municipalities, {len(districts)} districts")
    print("bounds", [round(v, 4) for v in aoi.total_bounds])


if __name__ == "__main__":
    main()
