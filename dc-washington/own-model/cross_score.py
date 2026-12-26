"""Cross-city test, step 3: score both regularized sets against LINZ outlines and draw a comparison."""
import json
import numpy as np, rasterio, cv2
from rasterio.features import rasterize
from shapely.geometry import shape, box
from evaluate import obj, report

X = r"D:\geoai\bank\cross"
with rasterio.open(X + r"\chch.tif") as s:
    img = np.ascontiguousarray(np.moveaxis(s.read(), 0, -1)[..., ::-1])
    T, B, (H, W) = s.transform, s.bounds, s.shape
AOI = box(*B)


def read(name):
    out = []
    for f in json.load(open(X + "\\" + name, encoding="utf-8-sig"))["features"]:
        if f.get("geometry"):
            g = shape(f["geometry"]).buffer(0).intersection(AOI)
            if g.area > 10:
                out.append(g)
    return out


ref = read("ref.geojson")
sets = {"esri": read("esri_reg.geojson"), "own": read("own_reg.geojson")}
mask = lambda gs: rasterize([(g, 1) for g in gs], out_shape=(H, W), transform=T, dtype="uint8").astype(bool)
rm = mask(ref)
res = {"reference": len(ref)}
for name, d in sets.items():
    dm = mask(d)
    tp, fp, fn = int((dm & rm).sum()), int((dm & ~rm).sum()), int((~dm & rm).sum())
    a, b = report(obj(d, ref), len(d), len(ref)), report(obj(d, ref, 0.75), len(d), len(ref))
    res[name] = dict(polygons=len(d), pixel_f1=round(2 * tp / (2 * tp + fp + fn), 3), pixel_p=round(tp / (tp + fp), 3),
                     pixel_r=round(tp / (tp + fn), 3), f1_at_50=a["f1"], p=a["p"], r=a["r"], f1_at_75=b["f1"])
    print(name, res[name])
json.dump(res, open(X + r"\compare.json", "w"), indent=1)


def panel(d, label, x0, y0, size):
    pic = cv2.resize(img[y0:y0 + size, x0:x0 + size], (1200, 1200), interpolation=cv2.INTER_AREA)
    k = 1200 / size
    for g in d:
        for part in getattr(g, "geoms", [g]):
            if part.geom_type == "Polygon":
                pts = np.array([(((~T) * c[:2])[0] - x0, ((~T) * c[:2])[1] - y0) for c in part.exterior.coords]) * k
                cv2.polylines(pic, [pts.astype(np.int32)], True, (0, 230, 255), 3, cv2.LINE_AA)
    cv2.rectangle(pic, (0, 0), (520, 70), (0, 0, 0), -1)
    cv2.putText(pic, label, (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    return pic


# two fixed windows (not picked by score): centre of the area and its north-west quarter, 180 m each
size = 1200
rows = []
for x0, y0 in ((W // 2 - size // 2, H // 2 - size // 2), (W // 4 - size // 2, H // 4 - size // 2)):
    ps = [panel(d, l, x0, y0, size) for d, l in ((ref, "Reference (LINZ)"), (sets["esri"], "Esri pretrained"), (sets["own"], "Own model (DC)"))]
    gap = np.full((1200, 12, 3), 255, np.uint8)
    rows.append(np.hstack([ps[0], gap, ps[1], gap, ps[2]]))
full = np.vstack([rows[0], np.full((12, rows[0].shape[1], 3), 255, np.uint8), rows[1]])
cv2.imwrite(X + r"\compare.jpg", full, [cv2.IMWRITE_JPEG_QUALITY, 90])
cv2.imwrite(X + r"\compare_small.jpg", cv2.resize(full, None, fx=0.55, fy=0.55, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("DONE")
