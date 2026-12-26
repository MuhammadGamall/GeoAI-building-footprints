"""Builds download lists for the image bank and the DC training set."""
import csv, random
from pyproj import Transformer

B = r"D:\geoai\bank"
rows = []  # source, theme, file, url, epsg, x0, y0, x1, y1, res


def grid(source, theme, lat, lon, epsg, gsd, n, url_fn, ext):
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    size = 2000 * gsd
    x, y = round(x - n * size / 2), round(y - n * size / 2)
    for r in range(n):
        for c in range(n):
            bb = (x + c * size, y + r * size, x + (c + 1) * size, y + (r + 1) * size)
            rows.append([source, theme, f"{source}_{theme}\\{theme}_{r}_{c}.{ext}",
                         url_fn(*bb), epsg, *bb, gsd])


def dc(x0, y0, x1, y1):
    return ("https://imagery.dcgis.dc.gov/dcgis/rest/services/Ortho/Ortho_2023/ImageServer/exportImage"
            f"?bbox={x0},{y0},{x1},{y1}&bboxSR=26985&imageSR=26985&size=2000,2000&format=jpg&compressionQuality=95&f=image")


def nl(x0, y0, x1, y1):
    return ("https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0?service=WMS&version=1.1.1&request=GetMap"
            "&layers=Actueel_orthoHR&styles=&srs=EPSG:28992&width=2000&height=2000&format=image/jpeg"
            f"&bbox={x0},{y0},{x1},{y1}")


for theme, lat, lon in [("construction", 38.875, -77.003), ("downtown", 38.902, -77.035),
                        ("railyard", 38.908, -77.003), ("residential", 38.935, -77.030)]:
    grid("dc", theme, lat, lon, 26985, 0.08, 4, dc, "jpg")
for theme, lat, lon in [("port_containers", 51.885, 4.440), ("greenhouses", 51.990, 4.230),
                        ("airport", 52.308, 4.765), ("canals_city", 52.370, 4.892),
                        ("construction", 52.355, 5.025), ("industrial", 51.915, 4.385),
                        ("suburb_solar", 52.395, 5.270)]:
    grid("nl", theme, lat, lon, 28992, 0.08, 4, nl, "jpg")

with open(B + r"\bank_list.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow("source theme file url epsg x0 y0 x1 y1 gsd".split())
    w.writerows(rows)
print("bank tiles", len(rows))

# DC training tiles (1024 px at 0.15 m). The test area (American University Park) is excluded: no training tile overlaps it.
random.seed(42)
T = 153.6
cand, seen = [], set()
while len(cand) < 3200:
    i, j = random.randrange(int(389500 / T), int(406500 / T)), random.randrange(int(128000 / T), int(147000 / T))
    if (i, j) in seen:
        continue
    seen.add((i, j))
    x0, y0 = i * T, j * T
    if x0 < 393190 and x0 + T > 391550 and y0 < 143040 and y0 + T > 141400:
        continue
    split = "val" if random.Random(int(x0 // 1000) * 1000 + int(y0 // 1000)).random() < 0.1 else "train"
    cand.append([f"{i}_{j}", split, round(x0, 1), round(y0, 1), round(x0 + T, 1), round(y0 + T, 1)])
with open(B + r"\train_list.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow("id split x0 y0 x1 y1".split())
    w.writerows(cand)
print("train candidates", len(cand))

