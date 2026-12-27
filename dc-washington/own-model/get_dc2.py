"""More DC training tiles from the candidate list (test area already excluded by plan.py)."""
import csv, os
from concurrent.futures import ThreadPoolExecutor
import requests

B = r"D:\geoai\bank"
rows = [r for r in csv.DictReader(open(B + r"\train_list.csv")) if r["split"] == "train"
        and not os.path.exists(rf"{B}\dc_train\train\{r['id']}.jpg")][::-1][:550]


def fetch(r):
    env = f"{r['x0']},{r['y0']},{r['x1']},{r['y1']}"
    img, lab = rf"{B}\dc_train\train\{r['id']}.jpg", rf"{B}\dc_train\train\{r['id']}.geojson"
    try:
        q = requests.get("https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/Planimetrics_2023/MapServer/1/query",
                         params=dict(geometry=env, geometryType="esriGeometryEnvelope", inSR=26985, outSR=26985,
                                     spatialRel="esriSpatialRelIntersects", outFields="OBJECTID", f="geojson"), timeout=90)
        if len(q.json()["features"]) < 3:
            return 0
        u = ("https://imagery.dcgis.dc.gov/dcgis/rest/services/Ortho/Ortho_2023/ImageServer/exportImage"
             f"?bbox={env}&bboxSR=26985&imageSR=26985&size=1024,1024&format=jpg&compressionQuality=92&f=image")
        data = requests.get(u, timeout=120).content
        if data[:2] != b"\xff\xd8" or len(data) < 5000:
            return 0
        open(lab, "wb").write(q.content)
        open(img, "wb").write(data)
        return 1
    except Exception as e:
        print("fail", r["id"], str(e)[:100], flush=True)
        return 0


print("requested", len(rows), flush=True)
kept = 0
with ThreadPoolExecutor(4) as ex:
    for n, k in enumerate(ex.map(fetch, rows), 1):
        kept += k
        if n % 100 == 0:
            print(n, "checked", kept, "kept", flush=True)
print("DONE", kept)

