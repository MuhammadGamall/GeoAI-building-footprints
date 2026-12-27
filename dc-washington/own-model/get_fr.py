"""France training tiles (1024 px at 0.15 m): IGN BD ORTHO imagery + BD TOPO buildings (Licence Ouverte)."""
import csv, json, os, random
from concurrent.futures import ThreadPoolExecutor
import requests
from pyproj import Transformer

B = r"D:\geoai\bank"
OUT = B + r"\fr_train"
T = 153.6
TO = Transformer.from_crs(4326, 2154, always_xy=True).transform
AREAS = [("stpriest_log", 45.705, 4.935, "train", 75), ("lyon_city", 45.760, 4.850, "train", 60),
         ("lille_ind", 50.575, 3.095, "train", 75), ("lille_city", 50.633, 3.060, "train", 50),
         ("blagnac_hangars", 43.630, 1.370, "train", 70), ("nantes_suburb", 47.240, -1.600, "train", 55),
         ("gennevilliers", 48.930, 2.300, "train", 75), ("bordeaux_city", 44.840, -0.575, "train", 50),
         ("vitrolles_ind", 43.430, 5.250, "train", 70), ("strasbourg_port", 48.560, 7.790, "train", 60),
         ("grenoble", 45.185, 5.720, "val", 35), ("rennes_ind", 48.095, -1.720, "val", 35)]


def tiles():
    rng, seen = random.Random(11), set()
    for name, lat, lon, split, n in AREAS:
        cx, cy = TO(lon, lat)
        got = 0
        while got < n:
            i = int((cx + rng.uniform(-1500, 1500)) // T)
            j = int((cy + rng.uniform(-1500, 1500)) // T)
            if (i, j) in seen:
                continue
            seen.add((i, j))
            got += 1
            x0, y0 = round(i * T, 1), round(j * T, 1)
            yield [f"fr_{name}_{i}_{j}", split, x0, y0, round(x0 + T, 1), round(y0 + T, 1)]


def fetch(row):
    key, split, x0, y0, x1, y1 = row
    img, lab = rf"{OUT}\{split}\{key}.jpg", rf"{OUT}\{split}\{key}.geojson"
    if os.path.exists(img) and os.path.exists(lab):
        return row
    bbox = f"{x0},{y0},{x1},{y1}"
    try:
        feats = requests.get("https://data.geopf.fr/wfs/ows", timeout=90, params=dict(
            SERVICE="WFS", VERSION="2.0.0", REQUEST="GetFeature", TYPENAMES="BDTOPO_V3:batiment", SRSNAME="EPSG:2154",
            BBOX=bbox + ",EPSG:2154", OUTPUTFORMAT="application/json", COUNT=2000)).json()["features"]
        if len(feats) < 2:
            return None
        u = ("https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=HR.ORTHOIMAGERY.ORTHOPHOTOS"
             f"&STYLES=&CRS=EPSG:2154&BBOX={bbox}&WIDTH=1024&HEIGHT=1024&FORMAT=image/jpeg")
        data = requests.get(u, timeout=120).content
        if data[:2] != b"\xff\xd8" or len(data) < 20000:
            return None
        open(img, "wb").write(data)
        json.dump({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
                   "geometry": f["geometry"]} for f in feats if f.get("geometry")]}, open(lab, "w"))
        return row
    except Exception as e:
        print("fail", key, str(e)[:150], flush=True)


for s in ("train", "val"):
    os.makedirs(rf"{OUT}\{s}", exist_ok=True)
rows = list(tiles())
print("requested", len(rows), flush=True)
done = []
with ThreadPoolExecutor(6) as ex:
    for n, r in enumerate(ex.map(fetch, rows), 1):
        if r:
            done.append(r)
        if n % 100 == 0:
            print(n, "checked", len(done), "kept", flush=True)
with open(B + r"\fr_list.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow("id split x0 y0 x1 y1".split())
    w.writerows(done)
print("DONE train", sum(r[1] == "train" for r in done), "val", sum(r[1] == "val" for r in done))
