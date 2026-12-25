"""Open vector layers for Riyadh, clipped to the city boundary.

* Buildings and roads: Overture Maps (buildings ODbL/CDLA mix, transportation ODbL), read straight
  from the public GeoParquet release on S3 with DuckDB - only row groups inside the AOI bbox are read.
* Construction sites mapped by OSM volunteers (landuse=construction), used as an independent
  reference for the Sentinel-2 construction detections.
"""
import duckdb
import geopandas as gpd
import requests
from shapely import wkb

from . import config
from .aoi import _overpass

RELEASE = "2026-12-16.0"
S3 = f"s3://overturemaps-us-west-2/release/{RELEASE}"


def _duck():
    con = duckdb.connect()
    for ext in ("httpfs", "spatial"):
        con.install_extension(ext)
        con.load_extension(ext)
    con.execute("SET s3_region='us-west-2'; SET s3_url_style='path';")
    return con


def overture(theme, kind, columns, where=""):
    aoi = gpd.read_file(config.WORK / "boundaries.gpkg", layer="aoi")
    x0, y0, x1, y1 = aoi.total_bounds
    q = f"""SELECT {columns}, ST_AsWKB(geometry) AS wkb
            FROM read_parquet('{S3}/theme={theme}/type={kind}/*', hive_partitioning=1)
            WHERE bbox.xmin < {x1} AND bbox.xmax > {x0} AND bbox.ymin < {y1} AND bbox.ymax > {y0} {where}"""
    df = _duck().execute(q).df()
    gdf = gpd.GeoDataFrame(df.drop(columns="wkb"), geometry=[wkb.loads(bytes(b)) for b in df.wkb], crs="EPSG:4326")
    return gpd.clip(gdf, aoi)


def osm_construction():
    aoi = gpd.read_file(config.WORK / "boundaries.gpkg", layer="aoi")
    x0, y0, x1, y1 = aoi.total_bounds
    els = _overpass(f"""[out:json][timeout:300];
(way["landuse"="construction"]({y0},{x0},{y1},{x1});
 rel["landuse"="construction"]({y0},{x0},{y1},{x1}););
out geom;""")
    from shapely.geometry import Polygon
    rows = []
    for e in els:
        g = e.get("geometry")
        if e["type"] == "way" and g and len(g) > 3:
            rows.append({"osm_id": e["id"], "name": e.get("tags", {}).get("name"),
                         "geometry": Polygon([(p["lon"], p["lat"]) for p in g]).buffer(0)})
    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    return gpd.clip(gdf, aoi) if len(gdf) else gdf


def main():
    out = config.OUT / "vectors"
    out.mkdir(parents=True, exist_ok=True)
    b = overture("buildings", "building", "id, height, num_floors, class")
    b.to_parquet(out / "buildings.parquet")
    print("buildings", len(b), flush=True)
    r = overture("transportation", "segment", "id, subtype, class", "AND subtype = 'road'")
    r = r[r.geometry.geom_type.isin(["LineString", "MultiLineString"])]
    r.to_parquet(out / "roads.parquet")
    print("road segments", len(r), flush=True)
    c = osm_construction()
    c.to_file(out / "osm_construction.gpkg", driver="GPKG")
    print("OSM construction polygons", len(c), flush=True)


if __name__ == "__main__":
    main()
