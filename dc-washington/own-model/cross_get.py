"""Download the 2020-2021 Christchurch orthophoto tiles, the imagery the LINZ outlines were captured from."""
import os
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin
import requests
from rasterio.warp import transform_bounds

OUT = r"D:\geoai\bank\images\nz_christchurch_2021"
BOUNDS = (1570000, 5179560, 1571200, 5181000)
ll = transform_bounds("EPSG:2193", "EPSG:4326", *BOUNDS)
base = "https://nz-imagery.s3-ap-southeast-2.amazonaws.com/canterbury/christchurch_2020-2021_0.075m/rgb/2193/collection.json"
S = requests.Session()
os.makedirs(OUT, exist_ok=True)
links = [urljoin(base, l["href"]) for l in S.get(base, timeout=60).json()["links"] if l["rel"] == "item"]


def check(u):
    it = S.get(u, timeout=60).json()
    a = it["bbox"]
    if a[0] < ll[2] and ll[0] < a[2] and a[1] < ll[3] and ll[1] < a[3]:
        return urljoin(u, it["assets"]["visual"]["href"])


with ThreadPoolExecutor(24) as ex:
    hits = [r for r in ex.map(check, links) if r]
print("tiles", len(hits), flush=True)


def get(u):
    p = os.path.join(OUT, u.split("/")[-1])
    if not os.path.exists(p):
        r = S.get(u, timeout=300)
        r.raise_for_status()
        open(p, "wb").write(r.content)


with ThreadPoolExecutor(4) as ex:
    list(ex.map(get, hits))
print("DONE", flush=True)
