import json, glob, os, numpy as np, rasterio
from rasterio.features import rasterize
from shapely.geometry import shape, box
from shapely.strtree import STRtree
from shapely.ops import unary_union
base = r"D:\geoai\dc"
with rasterio.open(base + r"\rgb2023.tif") as s:
    T, H, W, B = s.transform, s.height, s.width, s.bounds
AOI = box(*B)


def load(files):
    out = []
    for f in files:
        for ft in json.load(open(f, encoding="utf-8-sig"))["features"]:
            if ft.get("geometry"):
                g = shape(ft["geometry"]).buffer(0).intersection(AOI)
                if g.area > 1:
                    out.append(g)
    return out


def mask(gs):
    return rasterize([(g, 1) for g in gs], out_shape=(H, W), transform=T, dtype="uint8").astype(bool) if gs else np.zeros((H, W), bool)


def pix(a, b):
    tp = int((a & b).sum()); fp = int((a & ~b).sum()); fn = int((~a & b).sum())
    return dict(iou=round(tp / max(tp + fp + fn, 1), 3), f1=round(2 * tp / max(2 * tp + fp + fn, 1), 3))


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
    p, r = tp / max(len(det), 1), tp / max(len(ref), 1)
    return dict(det=len(det), ref=len(ref), p=round(p, 3), r=round(r, 3), f1=round(2 * p * r / max(p + r, 1e-9), 3))


mid = (B.left + B.right) / 2
halves = {"all": AOI, "west": box(B.left, B.bottom, mid, B.top), "east": box(mid, B.bottom, B.right, B.top)}
ref = load(glob.glob(base + r"\ref_buildings_*.geojson"))
res = {}
for n in ["bld_15", "bld_15_reg", "bld_30", "bld_30_reg"]:
    det = load([base + rf"\out\{n}.geojson"])
    dm, rm = mask(det), mask(ref)
    for hn, h in halves.items():
        m = mask([h])
        res[f"{n}|{hn}"] = dict(pixel=pix(dm & m, rm & m),
                                object=obj([g for g in det if h.contains(g.centroid)],
                                           [g for g in ref if h.contains(g.centroid)]))
        print(n, hn, res[f"{n}|{hn}"], flush=True)
road_ref = mask(load(glob.glob(base + r"\ref_roads_*.geojson")))
for f in glob.glob(base + r"\out\roads_*.tif"):
    with rasterio.open(f) as s:
        a = s.read(1, out_shape=(H, W))
        nd = s.nodata
    m = (a > 0) & (a != nd if nd is not None else True)
    res[os.path.basename(f)] = pix(m, road_ref)
    print(os.path.basename(f), res[os.path.basename(f)], "coverage", round(float(m.mean()), 3), "ref", round(float(road_ref.mean()), 3))
pref = load(glob.glob(base + r"\ref_pools_*.geojson"))
pdet = load([base + r"\out\pool.geojson"])
res["pool"] = obj(pdet, pref, 0.2)
print("pool", res["pool"])
json.dump(res, open(base + r"\out\scores.json", "w"), indent=1)
