"""Compare building polygons from one or more models against hand-drawn reference polygons.

Example:
  python compare.py --reference ref.gpkg --aoi aoi.gpkg --pred model_a=a.gpkg --pred model_b=b.shp --out report

The AOI is the area where the reference is complete. Nothing outside it is scored.
"""
import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely


def load(path, crs=None):
    """Read a polygon layer as valid single polygons in a projected CRS."""
    g = gpd.read_file(path)
    if g.crs is None:
        raise SystemExit(f"{path}: the layer has no CRS. Define it first.")
    if crs is None:
        crs = g.estimate_utm_crs() if g.crs.is_geographic else g.crs
    g = g.to_crs(crs)
    geom = g.geometry.dropna().make_valid().explode(index_parts=False)
    geom = geom[geom.geom_type.isin(["Polygon", "MultiPolygon"])]
    geom = geom.explode(index_parts=False)
    geom = geom[geom.area > 0]
    return gpd.GeoDataFrame(geometry=geom.reset_index(drop=True), crs=crs)


def scores(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def area_scores(ref, pred, aoi):
    a = shapely.intersection(shapely.union_all(ref.geometry.values), aoi)
    b = shapely.intersection(shapely.union_all(pred.geometry.values), aoi)
    inter = shapely.intersection(a, b).area
    fp, fn = b.area - inter, a.area - inter
    union = inter + fp + fn
    p, r, f1 = scores(inter, fp, fn)
    return {"area_iou": inter / union if union else 0.0, "area_precision": p,
            "area_recall": r, "area_f1": f1}


def inside(g, aoi):
    """Keep whole buildings whose representative point falls in the AOI."""
    return g[g.representative_point().within(aoi)].reset_index(drop=True)


def match(ref, pred, threshold):
    """One-to-one matching, best IoU first."""
    pairs = []
    if len(ref) and len(pred):
        ri, pi = ref.sindex.query(pred.geometry, predicate="intersects")[::-1]
        for r, p in zip(ri, pi):
            a, b = ref.geometry.iat[r], pred.geometry.iat[p]
            inter = a.intersection(b).area
            iou = inter / (a.area + b.area - inter)
            if iou >= threshold:
                pairs.append((iou, int(r), int(p)))
    used_r, used_p, ious = set(), set(), []
    for iou, r, p in sorted(pairs, reverse=True):
        if r not in used_r and p not in used_p:
            used_r.add(r)
            used_p.add(p)
            ious.append(iou)
    return used_r, used_p, ious


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--aoi", required=True, type=Path)
    ap.add_argument("--pred", required=True, action="append", metavar="NAME=PATH")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU needed to count a building as found")
    ap.add_argument("--out", type=Path, default=Path("comparison"))
    args = ap.parse_args()
    if not 0 < args.iou <= 1:
        raise SystemExit("--iou must be above 0 and at most 1")
    args.out.mkdir(parents=True, exist_ok=True)

    ref_all = load(args.reference)
    crs = ref_all.crs
    aoi = shapely.union_all(load(args.aoi, crs).geometry.values)
    ref = inside(ref_all, aoi)
    if not len(ref):
        raise SystemExit("No reference buildings inside the AOI.")

    rows = []
    for item in args.pred:
        name, sep, path = item.partition("=")
        if not sep:
            raise SystemExit(f"--pred must look like NAME=PATH, got: {item}")
        pred_all = load(path, crs)
        pred = inside(pred_all, aoi)
        used_r, used_p, ious = match(ref, pred, args.iou)
        tp, fp, fn = len(ious), len(pred) - len(ious), len(ref) - len(ious)
        p, r, f1 = scores(tp, fp, fn)
        rows.append({"model": name, **area_scores(ref_all, pred_all, aoi),
                     "reference_buildings": len(ref), "predicted_buildings": len(pred),
                     "found": tp, "false": fp, "missed": fn,
                     "object_precision": p, "object_recall": r, "object_f1": f1,
                     "mean_iou_of_found": sum(ious) / tp if tp else 0.0})
        for label, layer, used in (("missed", ref, used_r), ("false", pred, used_p)):
            err = layer[~layer.index.isin(used)]
            if len(err):
                err.to_file(args.out / f"{name}_{label}.gpkg", driver="GPKG")

    table = pd.DataFrame(rows)
    table.to_csv(args.out / "comparison.csv", index=False)
    print(table.set_index("model").T.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaved to: {args.out.resolve()}")


if __name__ == "__main__":
    main()
