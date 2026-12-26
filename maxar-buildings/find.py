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

WANT = {"turkey": (37.585, 36.93, "Kahramanmaras"),
        "Maui": (20.885, -156.68, "Lahaina"),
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
json.dump(rows, open(r"D:\geoai\maxar\tiles.json", "w"), indent=1)
for i, r in enumerate(rows):
    print(i, r["city"], r["date"], "offnadir", r["offnadir"], "cloud", r["cloud"], "gsd", r["gsd"])
