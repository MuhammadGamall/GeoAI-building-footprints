"""Two new blind cities (Hamilton, Dunedin). Settings are written to lock.json BEFORE any data is fetched or model run.
Step 1: imagery + LINZ outlines. Step 2: BUNYAN predictions. No scoring here."""
import glob, hashlib, json, os, time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin
import numpy as np, rasterio, requests, torch
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.transform import array_bounds
from rasterio.warp import transform_bounds
from shapely.geometry import mapping
from evaluate import predict
from sep_tune import polys
from train import net, B

X = B + r"\blind2"
CITIES = {
    "hamilton": ((1801480, 5814390, 1802680, 5815830), "waikato/hamilton_2020-2021_0.05m"),
    "dunedin": ((1405690, 4913640, 1406890, 4915080), "otago/dunedin_2018-2019_0.1m"),
}
URL = "https://services.arcgis.com/xdsHIIxuCWByZiCB/ArcGIS/rest/services/LINZ_NZ_Building_Outlines/FeatureServer/0/query"
WEIGHTS = B + r"\model3\best.pt"
os.makedirs(X, exist_ok=True)
if not os.path.exists(X + r"\lock.json"):
    json.dump(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), cities=CITIES, weights=WEIGHTS,
                   weights_sha256=hashlib.sha256(open(WEIGHTS, "rb").read()).hexdigest(),
                   primary=dict(scale="1x", thr=0.6, edge=0.1, grow=8), secondary=dict(edge=0.5), res=0.15,
                   regularize="RIGHT_ANGLES_AND_DIAGONALS 0.8", esri="BuildingFootprint_USA padding 128 threshold 0.5"),
              open(X + r"\lock.json", "w"), indent=1)
    print("locked", flush=True)
S = requests.Session()


def fetch(city, bounds, coll):
    out = B + "\\images\\nz_" + city
    os.makedirs(out, exist_ok=True)
    ll = transform_bounds("EPSG:2193", "EPSG:4326", *bounds)
    base = "https://nz-imagery.s3-ap-southeast-2.amazonaws.com/" + coll + "/rgb/2193/collection.json"
    links = [urljoin(base, l["href"]) for l in S.get(base, timeout=60).json()["links"] if l["rel"] == "item"]

    def check(u):
        it = S.get(u, timeout=60).json()
        a = it["bbox"]
        if a[0] < ll[2] and ll[0] < a[2] and a[1] < ll[3] and ll[1] < a[3]:
            return urljoin(u, it["assets"]["visual"]["href"])

    with ThreadPoolExecutor(24) as ex:
        hits = [r for r in ex.map(check, links) if r]
    print(city, "tiles", len(hits), flush=True)

    def get(u):
        p = os.path.join(out, u.split("/")[-1])
        if not os.path.exists(p):
            r = S.get(u, timeout=600)
            r.raise_for_status()
            open(p + ".part", "wb").write(r.content)
            os.replace(p + ".part", p)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(get, hits))
    srcs = [rasterio.open(os.path.join(out, u.split("/")[-1])) for u in hits]
    arr, T = merge(srcs, bounds=bounds, res=0.15, resampling=Resampling.average, indexes=[1, 2, 3])
    H, W = arr.shape[1:]
    print(city, "size", W, H, "empty share", float((arr.sum(0) == 0).mean()), flush=True)
    with rasterio.open(X + "\\" + city + ".tif", "w", driver="GTiff", width=W, height=H, count=3, dtype="uint8",
                       crs="EPSG:2193", transform=T, tiled=True, compress="lzw") as d:
        d.write(arr)
    feats, off = [], 0
    while True:
        r = S.get(URL, params=dict(where="1=1", geometry=",".join(map(str, array_bounds(H, W, T))),
                                   geometryType="esriGeometryEnvelope", inSR=2193, outSR=2193, outFields="*",
                                   f="geojson", resultOffset=off, resultRecordCount=1000), timeout=90)
        r.raise_for_status()
        page = r.json()["features"]
        if not page:
            break
        feats += page
        off += len(page)
    json.dump(dict(type="FeatureCollection", features=feats), open(X + "\\" + city + "_ref.geojson", "w"))
    print(city, "reference outlines", len(feats), flush=True)


def save(det, path):
    json.dump(dict(type="FeatureCollection", features=[dict(type="Feature", properties={}, geometry=mapping(g)) for g in det]),
              open(path, "w"))
    print(path, len(det), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    for c, (bounds, coll) in CITIES.items():
        fetch(c, bounds, coll)
    m = net(False)
    m.load_state_dict(torch.load(WEIGHTS))
    m.cuda().eval()
    for c in CITIES:
        with rasterio.open(X + "\\" + c + ".tif") as s:
            img, T = np.ascontiguousarray(np.moveaxis(s.read(), 0, -1)), s.transform
        h, w = img.shape[:2]
        acc = np.zeros((2, h, w), "float32")
        for y in range(0, h, 1536):
            for x in range(0, w, 1536):
                y0, x0 = max(0, y - 256), max(0, x - 256)
                y1, x1 = min(h, y + 1792), min(w, x + 1792)
                p = predict(m, np.ascontiguousarray(img[y0:y1, x0:x1]))
                ye, xe = min(h, y + 1536), min(w, x + 1536)
                acc[:, y:ye, x:xe] = p[:, y - y0:ye - y0, x - x0:xe - x0]
        save(polys(acc, T, 0.6, 0.1, 8), X + "\\" + c + "_bunyan.geojson")
        save(polys(acc, T, 0.6, 0.5, 8), X + "\\" + c + "_bunyanold.geojson")
    print("DONE")
