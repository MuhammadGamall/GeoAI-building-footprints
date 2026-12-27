"""Version 2 predictions on the two test areas (same settings as version 1, threshold 0.6)."""
import json
import numpy as np, rasterio, torch
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from shapely.geometry import mapping
from evaluate import predict, polygons, DC
from train import net, B

OUT2 = B + r"\model2"
model = net(False)
model.load_state_dict(torch.load(OUT2 + r"\best.pt"))
model.cuda().eval()


def save(det, name):
    json.dump(dict(type="FeatureCollection", features=[dict(type="Feature", properties={}, geometry=mapping(g)) for g in det]),
              open(OUT2 + "\\" + name, "w"))
    print(name, len(det), flush=True)


with rasterio.open(B + r"\cross\chch.tif") as s:
    save(polygons(predict(model, np.ascontiguousarray(np.moveaxis(s.read(), 0, -1))), s.transform, 0.6), "chch.geojson")
with rasterio.open(DC + r"\rgb2023.tif") as s:
    b = s.bounds
    W, H = round((b.right - b.left) / 0.15), round((b.top - b.bottom) / 0.15)
    img = np.moveaxis(s.read([1, 2, 3], out_shape=(3, H, W), resampling=Resampling.average), 0, -1)
save(polygons(predict(model, np.ascontiguousarray(img)), from_bounds(*b, W, H), 0.6), "dc.geojson")
print("DONE")
