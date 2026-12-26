"""Cross-city test, step 1: Christchurch mosaic at 0.15 m, LINZ reference outlines, own-model polygons."""
import glob, json, os
import numpy as np, rasterio, requests, torch
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.transform import array_bounds
from shapely.geometry import shape, mapping
from evaluate import predict, polygons
from train import net, OUT

B = r"D:\geoai\bank"
X = B + r"\cross"
os.makedirs(X, exist_ok=True)

srcs = [rasterio.open(f) for f in sorted(glob.glob(B + r"\images\nz_christchurch_2021\*.tiff"))]
arr, T = merge(srcs, bounds=(1570000, 5179560, 1571200, 5181000), res=0.15, resampling=Resampling.average, indexes=[1, 2, 3])
H, W = arr.shape[1:]
bounds = array_bounds(H, W, T)
print("crs", srcs[0].crs, "size", W, H, "bounds", bounds, flush=True)
with rasterio.open(X + r"\chch.tif", "w", driver="GTiff", width=W, height=H, count=3, dtype="uint8",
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
for k in ("capture_source_name", "capture_source_from", "capture_source_to", "building_outline_lifecycle"):
    vals = [f["properties"].get(k) for f in feats]
    if any(vals):
        print(k, sorted({str(v) for v in vals})[:8])
print("fields", list(feats[0]["properties"]))

model = net(False)
model.load_state_dict(torch.load(OUT + r"\best.pt"))
model.cuda().eval()
det = polygons(predict(model, np.ascontiguousarray(np.moveaxis(arr, 0, -1))), T, 0.6)
json.dump(dict(type="FeatureCollection", features=[dict(type="Feature", properties={}, geometry=mapping(g)) for g in det]),
          open(X + r"\own.geojson", "w"))
print("own polygons", len(det), "DONE")

