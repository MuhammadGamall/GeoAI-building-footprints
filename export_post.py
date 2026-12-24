"""Export the leak-free post-classification changes (the best scoring method) as polygons."""
import json

import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch

from change import CACHE, RUN, clean, export, load, pixel_scores, sliding

foot = smp.Unet("efficientnet-b4", encoder_weights=None, classes=1)
foot.load_state_dict(torch.load(RUN / "footprint.pt", map_location="cpu", weights_only=True))
foot.cuda().eval()
ta, tb, ty = load("test")
a, b = sliding(foot, [ta]) > 0.5, sliding(foot, [tb]) > 0.5
size = json.loads((RUN / "metrics.json").read_text())["post_classification_leak_free"]["min_pixels"]
mask = clean(a ^ b, size)
t = rasterio.Affine(*json.loads((CACHE / "test_transform.json").read_text()))
print("iou", round(pixel_scores(mask, ty)["iou"], 4))
print(export(mask, a, b, t, RUN / "test_changes_post.gpkg"))
