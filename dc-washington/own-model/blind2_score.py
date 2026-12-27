"""Scores Esri and BUNYAN on the two locked blind cities with the same metrics, and draws fixed-position panels."""
import json
import numpy as np, rasterio, cv2
from rasterio.features import rasterize
from shapely.geometry import shape, box
from evaluate import obj, report
from train import B

X = B + r"\blind2"


def read(path, aoi):
    g = [shape(f["geometry"]).buffer(0).intersection(aoi) for f in json.load(open(path, encoding="utf-8-sig"))["features"]
         if f.get("geometry")]
    return [x for x in g if x.area > 10]


out = {}
for city in ("hamilton", "dunedin"):
    with rasterio.open(X + "\\" + city + ".tif") as s:
        T, bb, (H, W) = s.transform, s.bounds, s.shape
        img = np.ascontiguousarray(np.moveaxis(s.read(), 0, -1)[..., ::-1])
    aoi = box(*bb)
    ref = read(X + "\\" + city + "_ref.geojson", aoi)
    det = {m: read(X + "\\" + city + "_" + m + "_reg.geojson", aoi) for m in ("esri", "bunyan", "bunyanold")}
    mask = lambda gs: rasterize([(g, 1) for g in gs], out_shape=(H, W), transform=T, dtype="uint8").astype(bool)
    rm = mask(ref)
    out[city] = {}
    for name, d in det.items():
        dm = mask(d)
        tp, fp, fn = int((dm & rm).sum()), int((dm & ~rm).sum()), int((~dm & rm).sum())
        a, b = report(obj(d, ref), len(d), len(ref)), report(obj(d, ref, 0.75), len(d), len(ref))
        out[city][name] = dict(polygons=len(d), ref=len(ref), pixel_f1=round(2 * tp / (2 * tp + fp + fn), 3),
                               p=a["p"], r=a["r"], f1_at_50=a["f1"], f1_at_75=b["f1"])
        print(city, name, out[city][name], flush=True)

    def panel(d, label, x0, y0, size):
        pic = cv2.resize(img[y0:y0 + size, x0:x0 + size], (900, 900), interpolation=cv2.INTER_AREA)
        k = 900 / size
        for g in d:
            for part in getattr(g, "geoms", [g]):
                if part.geom_type == "Polygon":
                    for ring in [part.exterior, *part.interiors]:
                        pts = np.array([(((~T) * c[:2])[0] - x0, ((~T) * c[:2])[1] - y0) for c in ring.coords]) * k
                        cv2.polylines(pic, [pts.astype(np.int32)], True, (0, 230, 255), 2, cv2.LINE_AA)
        cv2.rectangle(pic, (0, 0), (420, 56), (0, 0, 0), -1)
        cv2.putText(pic, label, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        return pic

    size, ps = 1200, []
    x0, y0 = W // 2 - size // 2, H // 2 - size // 2   # map centre, not picked by result
    for d, l in ((ref, "Reference (LINZ)"), (det["esri"], "Esri pretrained"), (det["bunyan"], "BUNYAN")):
        ps += [panel(d, l, x0, y0, size), np.full((900, 10, 3), 255, np.uint8)]
    cv2.imwrite(X + "\\" + city + "_compare.jpg", np.hstack(ps[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 88])
json.dump(out, open(X + r"\scores.json", "w"), indent=1)
print("DONE")
