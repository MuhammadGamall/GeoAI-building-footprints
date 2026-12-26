import rasterio, numpy as np
from rasterio.transform import from_origin
base = r"D:\geoai\dc"
for year in (2023, 2025):
    full = np.zeros((4, 8000, 8000), "uint8")
    for r in range(4):
        for c in range(4):
            with rasterio.open(rf"{base}\tiles\{year}_{r}_{c}.tif") as s:
                full[:, r * 2000:(r + 1) * 2000, c * 2000:(c + 1) * 2000] = s.read()[:4]
    for name, n in ((f"rgbn{year}", 4), (f"rgb{year}", 3)):
        with rasterio.open(rf"{base}\{name}.tif", "w", driver="GTiff", width=8000, height=8000, count=n,
                           dtype="uint8", crs="EPSG:26985", compress="deflate", tiled=True,
                           transform=from_origin(392050, 142540, 0.08, 0.08)) as d:
            d.write(full[:n])
    print(year, "ok", [round(float(b.mean()), 1) for b in full])
