"""Chooses BUNYAN inference settings (scales, merge rule, threshold) on validation tiles only."""
import json, random
import numpy as np, torch, cv2
from shapely.geometry import shape, box
import train3
from train import B, BOXES, load, net
from evaluate import predict, polygons, obj, report
from rasterio.transform import from_bounds


def multi(model, img, scales, rule):
    h, w = img.shape[:2]
    probs = []
    for s in scales:
        x = img if s == 1 else cv2.resize(img, (max(512, round(w * s)), max(512, round(h * s))), interpolation=cv2.INTER_AREA)
        p = predict(model, np.ascontiguousarray(x))
        if x.shape[:2] != (h, w):
            p = np.stack([cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR) for c in p])
        probs.append(p)
    if len(probs) == 1:
        return probs[0]
    out = np.mean(probs, axis=0)
    if rule == "bigroof":
        # keep the sharp edges of full resolution, let the coarse pass fill holes in roofs
        out = np.stack([np.maximum(probs[0][0], 0.9 * probs[1][0]), probs[0][1]])
    return out


SETTINGS = {"1x": ([1], "mean"), "tta_075_125": ([1, 0.75, 1.25], "mean"), "tta_1_05": ([1, 0.5], "mean"),
            "bigroof_05": ([1, 0.5], "bigroof")}

if __name__ == "__main__":
    torch.set_num_threads(4); cv2.setNumThreads(4)
    model = net(False)
    model.load_state_dict(torch.load(B + r"\model3\best.pt"))
    model.cuda().eval()
    files = train3.All("val").files
    random.seed(3)
    pick = []
    for r in ("dc", "nl", "fr"):
        fs = [f for f in files if train3.region(f) == r]
        pick += random.sample(fs, min(20, len(fs)))
    stats = {(n, t): [0, 0, 0] for n in SETTINGS for t in (0.4, 0.5, 0.6)}
    for i, f in enumerate(pick):
        img, _ = load(f)
        key = f.split("\\")[-1][:-4]
        T = from_bounds(*BOXES[key], img.shape[1], img.shape[0])
        aoi = box(*BOXES[key])
        ref = [shape(x["geometry"]).buffer(0).intersection(aoi) for x in json.load(open(f[:-4] + ".geojson", encoding="utf-8-sig"))["features"] if x.get("geometry")]
        ref = [g for g in ref if g.area >= 10]
        for n, (sc, rule) in SETTINGS.items():
            prob = multi(model, img, sc, rule)
            for t in (0.4, 0.5, 0.6):
                det = polygons(prob, T, t)
                s = stats[(n, t)]
                s[0] += obj(det, ref); s[1] += len(det); s[2] += len(ref)
        if i % 5 == 0:
            print(i, "of", len(pick), flush=True)
    res = {f"{n}@{t}": report(*s) for (n, t), s in stats.items()}
    for k, v in sorted(res.items(), key=lambda kv: -kv[1]["f1"]):
        print(k, v)
    n, t = max(stats, key=lambda k: report(*stats[k])["f1"])
    json.dump(dict(setting=n, thr=t, table=res), open(B + r"\model3\settings.json", "w"), indent=1)
    print("CHOSEN", n, t, "DONE")

