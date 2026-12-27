"""BUNYAN predictions on Wellington (blind), Christchurch and DC with the settings chosen on validation tiles,
plus version 1 and 2 on Wellington with their original settings."""
import json
import numpy as np, rasterio, torch
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from shapely.geometry import mapping
from evaluate import predict, polygons, DC
from train import net, B
from tune3 import multi, SETTINGS

torch.set_num_threads(4)
X, M3 = B + r"\blind", B + r"\model3"
cfg = json.load(open(M3 + r"\settings.json"))


def model(path):
    m = net(False)
    m.load_state_dict(torch.load(path))
    return m.cuda().eval()


def save(det, path):
    json.dump(dict(type="FeatureCollection", features=[dict(type="Feature", properties={}, geometry=mapping(g)) for g in det]),
              open(path, "w"))
    print(path, len(det), flush=True)


def big(m, img, T):
    """Large rasters in 2048 px blocks with 256 px margin, to keep memory low."""
    h, w = img.shape[:2]
    acc = np.zeros((2, h, w), "float32")
    for y in range(0, h, 1536):
        for x in range(0, w, 1536):
            y0, x0 = max(0, y - 256), max(0, x - 256)
            y1, x1 = min(h, y + 1792), min(w, x + 1792)
            p = multi(m, np.ascontiguousarray(img[y0:y1, x0:x1]), *SETTINGS[cfg["setting"]])
            ye, xe = min(h, y + 1536), min(w, x + 1536)
            acc[:, y:ye, x:xe] = p[:, y - y0:ye - y0, x - x0:xe - x0]
    return polygons(acc, T, cfg["thr"])


bunyan = model(M3 + r"\best.pt")
with rasterio.open(X + r"\wlg.tif") as s:
    img, T = np.ascontiguousarray(np.moveaxis(s.read(), 0, -1)), s.transform
save(big(bunyan, img, T), X + r"\bunyan.geojson")
for name, path in (("v1", B + r"\model\best.pt"), ("v2", B + r"\model2\best.pt")):
    save(polygons(predict(model(path), img), T, 0.6), X + "\\" + name + ".geojson")
with rasterio.open(B + r"\cross\chch.tif") as s:
    save(big(bunyan, np.ascontiguousarray(np.moveaxis(s.read(), 0, -1)), s.transform), M3 + r"\chch.geojson")
with rasterio.open(DC + r"\rgb2023.tif") as s:
    b = s.bounds
    W, H = round((b.right - b.left) / 0.15), round((b.top - b.bottom) / 0.15)
    img = np.moveaxis(s.read([1, 2, 3], out_shape=(3, H, W), resampling=Resampling.average), 0, -1)
save(big(bunyan, np.ascontiguousarray(img), from_bounds(*b, W, H)), M3 + r"\dc.geojson")
print("DONE")

