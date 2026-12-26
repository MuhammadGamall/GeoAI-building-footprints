"""Score the regularized footprints on the same test area and draw a zoomed comparison."""
import glob, json
import numpy as np, rasterio, cv2
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from shapely.geometry import shape, box
from evaluate import obj, report, DC, OUT

with rasterio.open(DC + r"\rgb2023.tif") as s:
    B = s.bounds
    W, H = round((B.right - B.left) / 0.15), round((B.top - B.bottom) / 0.15)
    img = np.moveaxis(s.read([1, 2, 3], out_shape=(3, H, W), resampling=Resampling.average), 0, -1)
T, AOI = from_bounds(*B, W, H), box(*B)


def read(path):
    g = [shape(f["geometry"]).buffer(0).intersection(AOI) for f in json.load(open(path, encoding="utf-8-sig"))["features"]]
    return [x for x in g if x.area > 1]


ref = [x for f in glob.glob(DC + r"\ref_buildings_*.geojson") for x in read(f)]
sets = {"esri": read(DC + r"\out\bld_15.geojson"), "esri_reg": read(OUT + r"\bld_esri_reg.geojson"), "own_raw": read(OUT + r"\bld_own.geojson"), "own_reg": read(OUT + r"\bld_own_reg.geojson")}
mask = lambda gs: rasterize([(g, 1) for g in gs], out_shape=(H, W), transform=T, dtype="uint8").astype(bool)
rm = mask(ref)
res = {}
for name, d in sets.items():
    dm = mask(d)
    tp, fp, fn = (dm & rm).sum(), (dm & ~rm).sum(), (~dm & rm).sum()
    res[name] = dict(pixel_iou=round(float(tp / (tp + fp + fn)), 3), pixel_f1=round(float(2 * tp / (2 * tp + fp + fn)), 3),
                     f1_at_50=report(obj(d, ref), len(d), len(ref))["f1"], f1_at_75=report(obj(d, ref, 0.75), len(d), len(ref))["f1"])
    print(name, res[name])
json.dump(res, open(OUT + r"\compare_reg.json", "w"), indent=1)

# zoomed picture, centre of the test area (120 m)
base = np.ascontiguousarray(img[..., ::-1])
size = int(120 / 0.15)
y0, x0 = (H - size) // 2, (W - size) // 2
pics = []
for d, label in ((ref, "Reference"), (sets["esri_reg"], "Esri pretrained"), (sets["own_reg"], "Own model")):
    pic = cv2.resize(base[y0:y0 + size, x0:x0 + size], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    for g in d:
        for part in getattr(g, "geoms", [g]):
            if part.geom_type == "Polygon":
                pts = np.array([(((~T) * c[:2])[0] - x0, ((~T) * c[:2])[1] - y0) for c in part.exterior.coords]) * 2
                cv2.polylines(pic, [pts.astype(np.int32)], True, (0, 230, 255), 3, cv2.LINE_AA)
    cv2.rectangle(pic, (0, 0), (520, 70), (0, 0, 0), -1)
    cv2.putText(pic, label, (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    pics += [pic, np.full((pic.shape[0], 12, 3), 255, np.uint8)]
cv2.imwrite(OUT + r"\compare_zoom.jpg", np.hstack(pics[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 92])
print("DONE")

