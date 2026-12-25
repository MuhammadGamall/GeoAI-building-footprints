"""Apply the trained land-cover U-Net to every year's composite (2019 to the latest year).
Pixels outside the city boundary are set to no-data, so every statistic is city-only."""
import geopandas as gpd
import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
from rasterio import features

from . import config
from .features import CHANNELS, load_year
from .model import predict


def city_mask(prof):
    aoi = gpd.read_file(config.WORK / "boundaries.gpkg", layer="aoi").to_crs(prof["crs"])
    return features.geometry_mask(aoi.geometry, out_shape=(prof["height"], prof["width"]),
                                  transform=prof["transform"], invert=True)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = smp.Unet("resnet34", encoder_weights=None, in_channels=len(CHANNELS), classes=4).to(device)
    model.load_state_dict(torch.load(config.OUT / "model" / "unet_landcover.pt", map_location=device))
    out = config.OUT / "landcover"
    out.mkdir(parents=True, exist_ok=True)
    inside = None
    for y in config.YEARS:
        src = config.WORK / "s2" / f"s2_{y}.tif"
        if not src.exists():
            print(y, "no composite, skipped")
            continue
        if (out / f"lc_{y}.tif").exists() and (out / f"lc_{y}.tif").stat().st_mtime > \
                (config.OUT / "model" / "unet_landcover.pt").stat().st_mtime:
            print(y, "map newer than model, kept")
            continue
        x, valid, prof = load_year(y)
        if inside is None:
            inside = city_mask(prof)
        cls, prob = predict(model, x, device)
        ok = valid & inside
        cls[~ok] = 255
        p = prof | {"count": 1, "dtype": "uint8", "nodata": 255, "predictor": 1}
        with rasterio.open(out / f"lc_{y}.tif", "w", **p) as dst:
            dst.write(cls, 1)
        with rasterio.open(out / f"pbuilt_{y}.tif", "w", **p) as dst:   # built probability x 200
            dst.write(np.where(ok, np.round(prob[1] * 200), 255).astype(np.uint8), 1)
        share = np.bincount(cls[ok], minlength=4) / ok.sum()
        print(y, "built %.1f%%  veg %.1f%%  open %.1f%%" % (share[1] * 100, share[2] * 100, share[0] * 100), flush=True)


if __name__ == "__main__":
    main()
