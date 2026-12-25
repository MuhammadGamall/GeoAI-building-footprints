"""Model inputs: 6 reflectance bands + 4 spectral indices, scaled to roughly [-1, 1]."""
import numpy as np
import rasterio

from . import config

CHANNELS = ["B02", "B03", "B04", "B08", "B11", "B12", "NDVI", "NDBI", "MNDWI", "BSI"]


def _nd(a, b):
    return (a - b) / np.maximum(a + b, 1e-6)


def load_year(year):
    """Return (features float16 [10,H,W], valid bool [H,W], profile)."""
    with rasterio.open(config.WORK / "s2" / f"s2_{year}.tif") as src:
        r = src.read().astype(np.float32) / 10000.0
        prof = src.profile
    blue, green, red, nir, swir1, swir2 = r
    valid = r.sum(0) > 0
    ndvi = _nd(nir, red)
    ndbi = _nd(swir1, nir)
    mndwi = _nd(green, swir1)
    bsi = _nd(swir1 + red, nir + blue)
    bands = np.clip(r, 0, 0.6) / 0.3 - 1.0          # 0..0.6 reflectance -> -1..1
    x = np.concatenate([bands, np.stack([ndvi, ndbi, mndwi, bsi])], 0)
    x[:, ~valid] = 0
    return x.astype(np.float16), valid, prof


def ndvi(year):
    with rasterio.open(config.WORK / "s2" / f"s2_{year}.tif") as src:
        red = src.read(3).astype(np.float32)
        nir = src.read(4).astype(np.float32)
    return _nd(nir, red), (red + nir) > 0
