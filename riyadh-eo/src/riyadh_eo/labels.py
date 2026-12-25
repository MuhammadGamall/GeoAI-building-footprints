"""Weak labels: Esri / Impact Observatory 10 m annual land cover (io-lulc-annual-v02, CC BY 4.0),
resampled onto the exact grid of the Sentinel-2 composites.

Esri classes -> project classes
  2 trees, 4 flooded vegetation, 5 crops   -> 2 vegetation
  7 built area                             -> 1 built
  8 bare ground, 11 rangeland              -> 0 open land (bare, desert, rangeland)
  1 water                                  -> 3 water
  0 no data, 9 snow, 10 clouds             -> 255 ignored
"""
import numpy as np
import odc.geo.geobox
import odc.stac
import planetary_computer
import pystac_client
import rasterio

from . import config
from .s2 import STAC, aoi_geometry

CLASSES = ["open land", "built", "vegetation", "water"]
LABEL_YEARS = range(2017, 2024)
LUT = np.full(256, 255, np.uint8)
LUT[[2, 4, 5]] = 2
LUT[7] = 1
LUT[[8, 11]] = 0
LUT[1] = 3


def reference_grid():
    ref = sorted((config.WORK / "s2").glob("s2_20??.tif"))[0]
    with rasterio.open(ref) as src:
        return src.profile, odc.geo.geobox.GeoBox((src.height, src.width), src.transform, src.crs)


def main():
    cat = pystac_client.Client.open(STAC, modifier=planetary_computer.sign_inplace)
    geom = aoi_geometry()
    prof, gbox = reference_grid()
    prof = prof | {"count": 1, "dtype": "uint8", "nodata": 255, "predictor": 1}
    out = config.WORK / "labels"
    out.mkdir(exist_ok=True)
    allitems = cat.search(collections=[config.LULC_COLLECTION], intersects=geom.__geo_interface__).item_collection()
    for year in LABEL_YEARS:
        path = out / f"lulc_{year}.tif"
        if path.exists():
            continue
        items = [i for i in allitems
                 if str(i.properties.get("start_datetime") or i.datetime)[:4] == str(year)]
        ds = odc.stac.load(items, bands=["data"], geobox=gbox, resampling="nearest")
        lab = LUT[ds["data"].max("time").values.astype(np.uint8)]
        with rasterio.open(path, "w", **prof) as dst:
            dst.write(lab, 1)
        u, c = np.unique(lab, return_counts=True)
        print(year, {(CLASSES[k] if k < 4 else "ignored"): round(v / lab.size * 100, 1)
                     for k, v in zip(u, c)}, flush=True)


if __name__ == "__main__":
    main()
