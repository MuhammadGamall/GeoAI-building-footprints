"""Premium slides with crisp vector outlines from the squared building polygons."""
import json
import os
import pickle

import cv2
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

import render as R

OUT, POSTS = R.OUT, r"D:\geoai\maxar\posts_v2"


def draw(img, polys, color, size=2000):
    """Draw polygons (image pixel coords) at 2x the panel size, then downsample for smooth edges."""
    s = size * 2
    k = s / img.size[0]
    base = np.array(img.resize((s, s), Image.LANCZOS)).astype(np.uint8)
    pts = [[np.round(np.asarray(r.coords) * k).astype(np.int32) for r in [p.exterior, *p.interiors]] for p in polys]
    fill = base.copy()
    for rings in pts:
        cv2.fillPoly(fill, rings, color)
    base = cv2.addWeighted(fill, 0.22, base, 0.78, 0)
    for rings in pts:
        cv2.polylines(base, rings, True, color, 6, cv2.LINE_AA)
    return Image.fromarray(base).resize((size, size), Image.LANCZOS)


def from_mask(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return [Polygon(c[:, 0, :]).simplify(1.0) for c in contours if cv2.contourArea(c) > 200]


def main():
    os.makedirs(POSTS, exist_ok=True)
    base = json.load(open(f"{OUT}/report.json"))
    ref = json.load(open(f"{OUT}/report_refined.json"))
    summary = {}
    for key, (city, date, gsd) in R.CITY.items():
        names = [n for n in ref if n.startswith(key)]
        avg = {k: float(np.mean([ref[n][k] for n in names])) for k in ("iou", "f1", "precision", "recall")}
        before = float(np.mean([base[n]["iou"] for n in names]))
        best = max(names, key=lambda n: ref[n]["iou"])
        area = R.district(base[best]["center_lonlat"]).encode("ascii", "ignore").decode()
        area = area.replace("Arrondissement de ", "").strip()
        summary[key] = {"before_iou": round(before, 3), "after": {k: round(v, 3) for k, v in avg.items()},
                        "shown": best, "area": area}
        img = Image.open(f"{OUT}/{best}_image.png").convert("RGB")
        with open(f"{OUT}/{best}_polys.pkl", "rb") as f:
            polys = pickle.load(f)
        truth = np.load(f"{OUT}/{best}_masks_ref.npz")["truth"]
        big = img.resize((2000, 2000), Image.LANCZOS)
        det = draw(img, polys, R.CYAN)
        refimg = draw(img, from_mask(truth), R.AMBER)
        sub = "  |  ".join(x for x in (area, f"Maxar satellite, {date}", gsd, "460 x 460 m") if x)
        stats = [(f"{avg['iou']:.2f}", "IoU"), (f"{avg['f1']:.2f}", "F1 score"),
                 (f"{avg['precision']:.0%}", "Precision"), (f"{avg['recall']:.0%}", "Recall")]
        note = (f"Scores: average of 4 test areas of this city not used in training (IoU before fine-tuning: "
                f"{before:.2f}). U-Net EfficientNet-B4, polygons squared.")
        args = (city, sub)
        R.slide(big, *args, "1 / Satellite image", R.FG, stats, note, f"{POSTS}/{key}_1_satellite.png")
        R.slide(refimg, *args, "2 / Reference buildings (open map data)", R.AMBER, stats, note,
                f"{POSTS}/{key}_2_reference.png")
        R.slide(det, *args, "3 / Building polygons extracted by AI", R.CYAN, stats, note,
                f"{POSTS}/{key}_3_detected.png")
        s = 2000
        cut = Image.new("L", (s, s), 0)
        ImageDraw.Draw(cut).polygon([(s * 0.62, 0), (s, 0), (s, s), (s * 0.38, s)], fill=255)
        split = Image.composite(det, big, cut)
        ImageDraw.Draw(split).line([(s * 0.62, 0), (s * 0.38, s)], fill=(255, 255, 255), width=6)
        R.slide(split, *args, "GeoAI building extraction  |  image vs AI", R.CYAN, stats, note,
                f"{POSTS}/{key}_0_cover.png")
    json.dump(summary, open(f"{POSTS}/summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
