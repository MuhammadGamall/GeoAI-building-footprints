"""BUNYAN against Esri and own v1/v2 on three test areas, all regularized, same metrics, plus a picture."""
import glob, json
import numpy as np, rasterio, cv2
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from shapely.geometry import shape, box
from evaluate import obj, report, DC
from train import B

M1, M2, M3, X, Y = B + r"\model", B + r"\model2", B + r"\model3", B + r"\cross", B + r"\blind"


def read(path, aoi, amin):
    g = [shape(f["geometry"]).buffer(0).intersection(aoi) for f in json.load(open(path, encoding="utf-8-sig"))["features"]
         if f.get("geometry")]
    return [x for x in g if x.area > amin]


def score(sets, ref, T, H, W):
    mask = lambda gs: rasterize([(g, 1) for g in gs], out_shape=(H, W), transform=T, dtype="uint8").astype(bool)
    rm, res = mask(ref), {}
    for name, d in sets.items():
        dm = mask(d)
        tp, fp, fn = int((dm & rm).sum()), int((dm & ~rm).sum()), int((~dm & rm).sum())
        a, b = report(obj(d, ref), len(d), len(ref)), report(obj(d, ref, 0.75), len(d), len(ref))
        res[name] = dict(polygons=len(d), ref=len(ref), pixel_f1=round(2 * tp / (2 * tp + fp + fn), 3), p=a["p"], r=a["r"],
                         f1_at_50=a["f1"], f1_at_75=b["f1"])
    return res


out, areas = {}, {}
for key, folder, tif, sets in (
        ("wellington_blind", Y, Y + r"\wlg.tif", {"esri": Y + r"\esri_reg.geojson", "v1": Y + r"\v1_reg.geojson",
                                                  "v2": Y + r"\v2_reg.geojson", "bunyan": Y + r"\bunyan_reg.geojson"}),
        ("christchurch", X, X + r"\chch.tif", {"esri": X + r"\esri_reg.geojson", "v1": X + r"\own_reg.geojson",
                                               "v2": M2 + r"\chch_reg.geojson", "bunyan": M3 + r"\chch_reg.geojson"})):
    with rasterio.open(tif) as s:
        T, bb, (H, W) = s.transform, s.bounds, s.shape
    aoi = box(*bb)
    ref = read(folder + r"\ref.geojson", aoi, 10)
    det = {n: read(p, aoi, 10) for n, p in sets.items()}
    out[key] = score(det, ref, T, H, W)
    areas[key] = (tif, T, H, W, ref, det)

with rasterio.open(DC + r"\rgb2023.tif") as s:
    b = s.bounds
w, h = round((b.right - b.left) / 0.15), round((b.top - b.bottom) / 0.15)
aoi = box(*b)
dref = [x for f in glob.glob(DC + r"\ref_buildings_*.geojson") for x in read(f, aoi, 1)]
out["dc_au_park"] = score({n: read(p, aoi, 1) for n, p in (("esri", M1 + r"\bld_esri_reg.geojson"), ("v1", M1 + r"\bld_own_reg.geojson"),
                           ("v2", M2 + r"\dc_reg.geojson"), ("bunyan", M3 + r"\dc_reg.geojson"))}, dref, from_bounds(*b, w, h), h, w)
for k, v in out.items():
    for n, r in v.items():
        print(k, n, r)
json.dump(out, open(M3 + r"\compare_v3.json", "w"), indent=1)

tif, T, H, W, ref, det = areas["wellington_blind"]
with rasterio.open(tif) as s:
    img = np.ascontiguousarray(np.moveaxis(s.read(), 0, -1)[..., ::-1])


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


size, rows = 1200, []
for fx, fy in ((0.5, 0.5), (0.25, 0.25)):   # fixed positions, not picked by result
    x0, y0 = int(W * fx) - size // 2, int(H * fy) - size // 2
    ps = []
    for d, l in ((ref, "Reference (LINZ)"), (det["esri"], "Esri pretrained"), (det["v2"], "Own v2"), (det["bunyan"], "BUNYAN")):
        ps += [panel(d, l, x0, y0, size), np.full((900, 10, 3), 255, np.uint8)]
    rows.append(np.hstack(ps[:-1]))
cv2.imwrite(M3 + r"\compare_v3.jpg", np.vstack([rows[0], np.full((10, rows[0].shape[1], 3), 255, np.uint8), rows[1]]),
            [cv2.IMWRITE_JPEG_QUALITY, 85])
print("DONE")
