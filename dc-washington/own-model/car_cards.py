"""One card per DC theme: detected cars drawn on a 160 m crop (densest window), plus a 2x2 overview."""
import json, os
import numpy as np, rasterio, cv2
from shapely.geometry import shape
B = r"D:\geoai\bank"
os.makedirs(B + r"\cards", exist_ok=True)
tiles, summary = [], {}
for theme in ("dc_downtown", "dc_railyard", "dc_residential", "dc_construction"):
    with rasterio.open(B + rf"\mosaic\{theme}.tif") as s:
        img = np.ascontiguousarray(np.moveaxis(s.read([3, 2, 1]), 0, -1))
        inv = ~s.transform
    polys = [shape(f["geometry"]) for f in json.load(open(B + rf"\out\car_{theme}.geojson", encoding="utf-8-sig"))["features"] if f.get("geometry")]
    pts = np.array([inv * (p.centroid.x, p.centroid.y) for p in polys])
    for p in polys:
        for part in getattr(p, "geoms", [p]):
            xy = np.array([inv * c[:2] for c in part.exterior.coords], np.int32)
            cv2.polylines(img, [xy], True, (0, 230, 255), 3, cv2.LINE_AA)
    n, (size, step) = 0, (2000, 500)
    for y in range(0, img.shape[0] - size + 1, step):
        for x in range(0, img.shape[1] - size + 1, step):
            c = int(((pts[:, 0] >= x) & (pts[:, 0] < x + size) & (pts[:, 1] >= y) & (pts[:, 1] < y + size)).sum())
            if c > n:
                n, best = c, (x, y)
    x, y = best
    crop = img[y:y + size, x:x + size].copy()
    cv2.rectangle(crop, (0, 0), (1500, 110), (0, 0, 0), -1)
    cv2.putText(crop, f"Vehicles detected: {n} in 160 x 160 m", (24, 76), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.putText(crop, "Imagery: DC Open Data, CC BY 4.0", (1180, size - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.imwrite(B + rf"\cards\cars_{theme}.jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    summary[theme] = dict(total=len(polys), crop=n)
    tiles.append(cv2.resize(crop, (1000, 1000), interpolation=cv2.INTER_AREA))
cv2.imwrite(B + r"\cards\cars_overview.jpg", np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]), [cv2.IMWRITE_JPEG_QUALITY, 90])
print(summary)
