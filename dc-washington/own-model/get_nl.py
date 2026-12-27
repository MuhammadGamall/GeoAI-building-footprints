"""Netherlands training tiles (1024 px at 0.15 m): PDOK aerial imagery (CC BY 4.0) + BAG buildings (CC0).
Areas are chosen for large roofs (port, industry, logistics) plus city, suburb and new construction.
Tiles that overlap the image bank are skipped, so bank detections stay honest."""
import csv, json, os, random
from concurrent.futures import ThreadPoolExecutor
import requests
from pyproj import Transformer

B = r"D:\geoai\bank"
OUT = B + r"\nl_train"
T = 153.6
TO_RD = Transformer.from_crs(4326, 28992, always_xy=True).transform
# name, lat, lon, split, tiles
AREAS = [("waalhaven", 51.885, 4.425, "train", 70), ("westpoort", 52.405, 4.825, "train", 70),
         ("eindhoven_ind", 51.450, 5.415, "train", 70), ("tilburg_log", 51.585, 5.010, "train", 70),
         ("venlo_log", 51.385, 6.135, "train", 60), ("westland", 52.000, 4.200, "train", 50),
         ("utrecht_city", 52.092, 5.118, "train", 60), ("hague_city", 52.078, 4.310, "train", 50),
         ("almere_suburb", 52.372, 5.215, "train", 50), ("leidsche_rijn", 52.098, 5.045, "train", 50),
         ("groningen", 53.215, 6.575, "train", 40),
         ("breda_ind", 51.600, 4.740, "val", 35), ("arnhem", 51.982, 5.900, "val", 35)]

bank = [[float(r[k]) for k in ("x0", "y0", "x1", "y1")]
        for r in csv.DictReader(open(B + r"\bank_list.csv")) if r["source"] == "nl"]


def tiles():
    rng, seen = random.Random(7), set()
    for name, lat, lon, split, n in AREAS:
        cx, cy = TO_RD(lon, lat)
        got = 0
        for _ in range(n * 20):
            if got >= n:
                break
            i = int((cx + rng.uniform(-1400, 1400)) // T)
            j = int((cy + rng.uniform(-1400, 1400)) // T)
            x0, y0 = round(i * T, 1), round(j * T, 1)
            x1, y1 = round(x0 + T, 1), round(y0 + T, 1)
            if (i, j) in seen or any(x0 < b[2] and x1 > b[0] and y0 < b[3] and y1 > b[1] for b in bank):
                continue
            seen.add((i, j))
            got += 1
            yield [f"nl_{name}_{i}_{j}", split, x0, y0, x1, y1]


def fetch(row):
    key, split, x0, y0, x1, y1 = row
    img, lab = rf"{OUT}\{split}\{key}.jpg", rf"{OUT}\{split}\{key}.geojson"
    if os.path.exists(img) and os.path.exists(lab):
        return row
    bbox = f"{x0},{y0},{x1},{y1}"
    try:
        feats, start = [], 0
        while True:
            r = requests.get("https://service.pdok.nl/lv/bag/wfs/v2_0", timeout=120, params=dict(
                service="WFS", version="2.0.0", request="GetFeature", typeNames="bag:pand", srsName="EPSG:28992",
                bbox=bbox + ",EPSG:28992", outputFormat="application/json", count=1000, startIndex=start))
            page = r.json()["features"]
            feats += page
            if len(page) < 1000:
                break
            start += 1000
        # planned or just-started buildings are not visible as roofs
        feats = [f for f in feats if f["properties"].get("status") not in
                 ("Bouwvergunning verleend", "Bouw gestart", "Pand gesloopt", "Niet gerealiseerd pand")]
        if len(feats) < 2:
            return None
        u = ("https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0?service=WMS&version=1.1.1&request=GetMap"
             "&layers=Actueel_orthoHR&styles=&srs=EPSG:28992&width=1024&height=1024&format=image/jpeg"
             f"&bbox={bbox}")
        data = requests.get(u, timeout=180).content
        if data[:2] != b"\xff\xd8" or len(data) < 20000:
            return None
        open(img, "wb").write(data)
        json.dump({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
                   "geometry": f["geometry"]} for f in feats]}, open(lab, "w"))
        return row
    except Exception as e:
        print("fail", key, e, flush=True)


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
with open(B + r"\nl_list.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow("id split x0 y0 x1 y1".split())
    w.writerows(done)
print("DONE train", sum(r[1] == "train" for r in done), "val", sum(r[1] == "val" for r in done))
