"""Drop vehicle detections that fall on water (DC Planimetrics 2023 waterbodies, CC BY 4.0)."""
import json, rasterio, requests
from shapely.geometry import shape
from shapely.ops import unary_union
B = r"D:\geoai\bank"
URL = "https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/Planimetrics_2023/MapServer/14/query"
for theme in ("dc_downtown", "dc_railyard", "dc_residential", "dc_construction"):
    with rasterio.open(B + rf"\mosaic\{theme}.tif") as s:
        b = s.bounds
    r = requests.get(URL, params=dict(geometry=f"{b.left},{b.bottom},{b.right},{b.top}", geometryType="esriGeometryEnvelope",
                                      inSR=26985, outSR=26985, outFields="OBJECTID", f="geojson"), timeout=90)
    r.raise_for_status()
    water = unary_union([shape(f["geometry"]).buffer(0) for f in r.json()["features"]])
    path = B + rf"\out\car_{theme}.geojson"
    fc = json.load(open(path, encoding="utf-8-sig"))
    keep = [f for f in fc["features"] if f.get("geometry") and not water.intersects(shape(f["geometry"]).centroid)]
    print(theme, "before", len(fc["features"]), "after", len(keep), "water polygons", len(r.json()["features"]))
    fc["features"] = keep
    json.dump(fc, open(path, "w"))
