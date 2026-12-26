import json
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin

import requests

ROOT = "https://maxar-opendata.s3.amazonaws.com/events/"
S = requests.Session()


def get(url):
    for i in range(3):
        try:
            return S.get(url, timeout=60).json()
        except Exception:
            if i == 2:
                raise


def links(url, doc, rel):
    return [urljoin(url, l["href"]) for l in doc["links"] if l["rel"] == rel]


cat = get(ROOT + "catalog.json")
events = links(ROOT + "catalog.json", cat, "child")
print(len(events), "events:", ", ".join(e.split("/events/")[1].split("/")[0] for e in events))

WANT = {
 "HurricaneMilton": (27.79, -82.66, "St Petersburg FL"),
 "Hurricane-Ian": (26.62, -81.87, "Fort Myers FL"),
 "LosAngeles": (34.19, -118.13, "Altadena CA"),
 "Floods-Spain": (39.425, -0.415, "Valencia Spain"),
 "Emilia": (44.29, 11.88, "Faenza Italy"),
 "Brazil": (-30.02, -51.20, "Porto Alegre"),
 "Myanmar": (21.96, 96.09, "Mandalay"),
 "Morocco-Earthquake": (31.64, -8.01, "Marrakech"),
 "Libya": (32.765, 22.64, "Derna"),
 "Japan": (37.39, 136.90, "Wajima Japan"),
 "Texas-Flooding": (30.05, -99.14, "Kerrville TX"),
 "Marshall": (39.95, -105.16, "Superior CO"),
}
rows = []
for key, (lat, lon, city) in WANT.items():
    url = next((e for e in events if key.lower() in e.lower()), None)
    if not url:
        print("no event for", key)
        continue
    acqs = links(url, get(url), "child")

    def items_of(a):
        return links(a, get(a), "item")

    with ThreadPoolExecutor(16) as ex:
        items = [i for lst in ex.map(items_of, acqs) for i in lst]
        docs = list(ex.map(lambda u: (u, get(u)), items))
    print(url, len(docs), "tiles")
    for u, d in docs:
        x0, y0, x1, y1 = d["bbox"]
        if x0 <= lon <= x1 and y0 <= lat <= y1:
            p = d["properties"]
            rows.append({"city": city, "date": p["datetime"][:10], "offnadir": p.get("view:off_nadir"),
                         "cloud": p.get("tile:clouds_percent"), "gsd": p.get("gsd"),
                         "lat": lat, "lon": lon, "visual": urljoin(u, d["assets"]["visual"]["href"])})
rows.sort(key=lambda r: (r["city"], r["offnadir"] or 99))
json.dump(rows, open(r"D:\geoai\maxar\tiles2.json", "w"), indent=1)
for i, r in enumerate(rows):
    print(i, r["city"], r["date"], "offnadir", r["offnadir"], "cloud", r["cloud"], "gsd", r["gsd"])

