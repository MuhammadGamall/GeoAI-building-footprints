"""Tune instance separation (edge threshold, growth distance, mask threshold) on validation tiles only."""
import json, random
import numpy as np, torch, cv2
from scipy import ndimage
from rasterio.features import shapes
from rasterio.transform import from_bounds
from shapely.geometry import shape, box
import train3
from train import B, BOXES, load, net
from evaluate import predict, obj, report


def polys(prob, T, thr, edge, grow, min_area=10):
    fill = prob[0] > thr
    seeds, _ = ndimage.label(fill & (prob[1] < edge))
    if seeds.max() == 0:
        return []
    dist, (iy, ix) = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
    lab = np.where(fill, seeds[iy, ix], 0).astype("int32")
    lab[(dist > grow) & (seeds == 0)] = 0
    out = [shape(g).simplify(0.2) for g, v in shapes(lab, mask=lab > 0, transform=T)]
    return [g for g in out if g.area >= min_area]


if __name__ == "__main__":
    torch.set_num_threads(4); cv2.setNumThreads(4)
    model = net(False)
    model.load_state_dict(torch.load(B + r"\model3\best.pt"))
    model.cuda().eval()
    files = train3.All("val").files
    random.seed(11)
    pick = []
    for r in ("dc", "nl", "fr"):
        fs = [f for f in files if train3.region(f) == r]
        pick += random.sample(fs, min(30, len(fs)))
    combos = [(t, e, g) for t in (0.45, 0.6) for e in (0.1, 0.25, 0.5, 0.75, 1.01) for g in (8, 20)]
    stats = {c: [0, 0, 0] for c in combos}
    for i, f in enumerate(pick):
        img, _ = load(f)
        key = f.split("\\")[-1][:-4]
        T = from_bounds(*BOXES[key], img.shape[1], img.shape[0])
        aoi = box(*BOXES[key])
        ref = [shape(x["geometry"]).buffer(0).intersection(aoi) for x in json.load(open(f[:-4] + ".geojson", encoding="utf-8-sig"))["features"] if x.get("geometry")]
        ref = [g for g in ref if g.area >= 10]
        prob = predict(model, img)
        for c in combos:
            det = polys(prob, T, *c)
            s = stats[c]
            s[0] += obj(det, ref); s[1] += len(det); s[2] += len(ref)
        if i % 10 == 0:
            print(i, "of", len(pick), flush=True)
    res = sorted(((report(*s), c) for c, s in stats.items()), key=lambda x: -x[0]["f1"])
    for r, c in res[:8]:
        print("thr/edge/grow", c, r)
    print("current 0.6/0.5/8", report(*stats[(0.6, 0.5, 8)]))
    json.dump(dict(best=res[0][1]), open(B + r"\model3\sep.json", "w"))
    print("DONE")
