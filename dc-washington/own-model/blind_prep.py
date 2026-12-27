"""Blind test city (Wellington, Newtown): mosaic at 0.15 m and LINZ reference outlines. No model is run here."""
import glob, json, os
import numpy as np, rasterio, requests
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.transform import array_bounds

B = r"D:\geoai\bank"
X = B + r"\blind"
os.makedirs(X, exist_ok=True)
srcs = [rasterio.open(f) for f in sorted(glob.glob(B + r"\images\nz_wellington_2021\*.tiff"))]
arr, T = merge(srcs, bounds=(1748400, 5424800, 1749600, 5426240), res=0.15, resampling=Resampling.average, indexes=[1, 2, 3])
H, W = arr.shape[1:]
bounds = array_bounds(H, W, T)
print("size", W, H, "empty share", float((arr.sum(0) == 0).mean()))
with rasterio.open(X + r"\wlg.tif", "w", driver="GTiff", width=W, height=H, count=3, dtype="uint8",
                   crs="EPSG:2193", transform=T, tiled=True, compress="lzw") as d:
    d.write(arr)
URL = "https://services.arcgis.com/xdsHIIxuCWByZiCB/ArcGIS/rest/services/LINZ_NZ_Building_Outlines/FeatureServer/0/query"
feats, off = [], 0
while True:
    r = requests.get(URL, params=dict(where="1=1", geometry=",".join(map(str, bounds)), geometryType="esriGeometryEnvelope",
                                      inSR=2193, outSR=2193, outFields="*", f="geojson", resultOffset=off,
                                      resultRecordCount=1000), timeout=90)
    r.raise_for_status()
    page = r.json()["features"]
    feats += page
    off += len(page)
    if not page:
        break
json.dump(dict(type="FeatureCollection", features=feats), open(X + r"\ref.geojson", "w"))
print("reference outlines", len(feats))
for k in ("capture_source_name", "capture_source_from", "capture_source_to"):
    print(k, sorted({str(f["properties"].get(k)) for f in feats})[:8])
