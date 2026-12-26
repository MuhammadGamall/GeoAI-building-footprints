"""Scores the own model and the Esri model on the same held-out area (American University Park, DC).
The threshold is chosen on validation tiles only, then applied once to the test area."""
import glob, json, sys
import numpy as np, rasterio, torch, cv2
from rasterio.enums import Resampling
from rasterio.features import rasterize, shapes
from rasterio.transform import from_bounds
from scipy import ndimage
from shapely.geometry import shape, box, mapping
from shapely.strtree import STRtree
from train import net, load, Tiles, MEAN, STD, OUT

DC = r"D:\geoai\dc"


@torch.no_grad()
def predict(model, img, win=512, step=256):
    h, w = img.shape[:2]
    x = torch.from_numpy(((img.astype("float32") / 255 - MEAN) / STD).transpose(2, 0, 1))[None]
    acc = torch.zeros(2, h, w); n = torch.zeros(h, w)
    ys = sorted({min(y, h - win) for y in range(0, h, step)})
    xs = sorted({min(v, w - win) for v in range(0, w, step)})
    weight = torch.from_numpy(np.outer(np.hanning(win + 2)[1:-1], np.hanning(win + 2)[1:-1]).astype("float32")) + 1e-3
    for y in ys:
        for x0 in xs:
            t = x[:, :, y:y + win, x0:x0 + win].cuda()
            with torch.autocast("cuda"):
                p = sum(torch.flip(model(torch.flip(t, d)), d) if d else model(t)
                        for d in ([], [2], [3], [2, 3])) / 4
            acc[:, y:y + win, x0:x0 + win] += p[0].float().sigmoid().cpu() * weight
            n[y:y + win, x0:x0 + win] += weight
    return (acc / n).numpy()


def polygons(prob, T, thr, min_area=10):
    fill = prob[0] > thr
    seeds, _ = ndimage.label(fill & (prob[1] < 0.5))
    if seeds.max() == 0:
        return []
    dist, (iy, ix) = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
    lab = np.where(fill, seeds[iy, ix], 0).astype("int32")
    lab[(dist > 8) & (seeds == 0)] = 0
    out = [shape(g).simplify(0.2) for g, v in shapes(lab, mask=lab > 0, transform=T)]
    return [g for g in out if g.area >= min_area]


def obj(det, ref, thr=0.5):
    tree, used, tp = STRtree(ref), set(), 0
    for d in sorted(det, key=lambda g: -g.area):
        best, bi = 0, None
        for i in tree.query(d):
            if i in used:
                continue
            inter = d.intersection(ref[i]).area
            v = inter / (d.area + ref[i].area - inter)
            if v > best:
                best, bi = v, i
        if best >= thr:
            tp += 1; used.add(bi)
    return tp


def report(tp, nd, nr):
    p, r = tp / max(nd, 1), tp / max(nr, 1)
    return dict(det=nd, ref=nr, p=round(p, 3), r=round(r, 3), f1=round(2 * p * r / max(p + r, 1e-9), 3))


if __name__ == "__main__":
    model = net(False); model.load_state_dict(torch.load(OUT + r"\best.pt")); model.cuda().eval()
    # 1) threshold on validation tiles
    va = Tiles("val")
    files = va.files[:60]
    stats = {t: [0, 0, 0] for t in (0.3, 0.4, 0.5, 0.6)}
    for f in files:
        img, m = load(f)
        prob = predict(model, img)
        T = from_bounds(0, 0, img.shape[1] * 0.15, img.shape[0] * 0.15, img.shape[1], img.shape[0])
        ref = [shape(g) for g, v in shapes(m[..., 0], mask=m[..., 0] > 0, transform=T)]
        for t, s in stats.items():
            det = polygons(prob, T, t)
            s[0] += obj(det, ref); s[1] += len(det); s[2] += len(ref)
    thr = max(stats, key=lambda t: report(*stats[t])["f1"])
    print("val", {t: report(*s)["f1"] for t, s in stats.items()}, "chosen", thr)
    # 2) test area, once
    with rasterio.open(DC + r"\rgb2023.tif") as s:
        B = s.bounds
        W, H = round((B.right - B.left) / 0.15), round((B.top - B.bottom) / 0.15)
        img = np.moveaxis(s.read([1, 2, 3], out_shape=(3, H, W), resampling=Resampling.average), 0, -1)
    T = from_bounds(*B, W, H)
    AOI = box(*B)
    det = polygons(predict(model, img), T, thr)
    ref = []
    for f in glob.glob(DC + r"\ref_buildings_*.geojson"):
        for ft in json.load(open(f, encoding="utf-8-sig"))["features"]:
            g = shape(ft["geometry"]).buffer(0).intersection(AOI)
            if g.area > 1:
                ref.append(g)
    esri = [shape(f["geometry"]).buffer(0).intersection(AOI) for f in json.load(open(DC + r"\out\bld_15.geojson", encoding="utf-8-sig"))["features"]]
    esri = [g for g in esri if g.area > 1]
    mask = lambda gs: rasterize([(g, 1) for g in gs], out_shape=(H, W), transform=T, dtype="uint8").astype(bool)
    rm = mask(ref)
    res = dict(threshold=thr)
    for name, d in (("own", det), ("esri", esri)):
        dm = mask(d)
        tp, fp, fn = (dm & rm).sum(), (dm & ~rm).sum(), (~dm & rm).sum()
        res[name] = dict(pixel_iou=round(float(tp / (tp + fp + fn)), 3), pixel_f1=round(float(2 * tp / (2 * tp + fp + fn)), 3),
                         object=report(obj(d, ref), len(d), len(ref)))
        print(name, res[name])
    json.dump(res, open(OUT + r"\compare.json", "w"), indent=1)
    json.dump(dict(type="FeatureCollection", crs={"type": "name", "properties": {"name": "EPSG:26985"}},
                   features=[dict(type="Feature", properties={}, geometry=mapping(g)) for g in det]),
              open(OUT + r"\bld_own.geojson", "w"))
    # side by side picture
    base = np.ascontiguousarray(img[..., ::-1])
    pics = []
    for d, label in ((ref, "Reference (DC GIS)"), (esri, "Esri pretrained"), (det, "Own model")):
        pic = base.copy()
        inv = ~T
        for g in d:
            for part in getattr(g, "geoms", [g]):
                if part.geom_type == "Polygon":
                    pts = np.array([inv * c[:2] for c in part.exterior.coords], np.int32)
                    cv2.polylines(pic, [pts], True, (0, 220, 255), 3, cv2.LINE_AA)
        cv2.rectangle(pic, (0, 0), (900, 90), (0, 0, 0), -1)
        cv2.putText(pic, label, (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3, cv2.LINE_AA)
        pics.append(pic)
    cv2.imwrite(OUT + r"\compare.jpg", np.hstack(pics)[:, ::1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("DONE")
