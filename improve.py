"""Test-time augmentation + threshold tuning. The threshold is chosen on val, then applied to test.

Run folder and encoder follow GEOAI_RUN / GEOAI_ENCODER (see common.py).
"""
import json

import torch
from torch.utils.data import DataLoader

from common import ENCODER, RUNS, Buildings, Metrics, build_model

THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]


def tta_prob(model, x):
    """Average probabilities over the 8 flips/rotations of each tile."""
    total = 0
    for flip in (False, True):
        xf = torch.flip(x, dims=[3]) if flip else x
        for k in range(4):
            p = torch.sigmoid(model(torch.rot90(xf, k, dims=[2, 3])).float())
            p = torch.rot90(p, -k, dims=[2, 3])
            total = total + (torch.flip(p, dims=[3]) if flip else p)
    return total / 8


def run(model, split, thresholds):
    dl = DataLoader(Buildings(split), batch_size=6, num_workers=4, pin_memory=True)
    ms = {t: Metrics() for t in thresholds}
    with torch.no_grad(), torch.autocast("cuda"):
        for x, y in dl:
            p = tta_prob(model, x.cuda()).clamp(1e-6, 1 - 1e-6)
            logits, y = torch.logit(p), y.cuda()
            for t, m in ms.items():
                m.update(logits, y, t)
    return {t: m.result() for t, m in ms.items()}


def main():
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(RUNS / "best.pt", map_location="cpu", weights_only=True))
    model.cuda().eval()

    val = run(model, "val", THRESHOLDS)
    best_t = max(val, key=lambda t: val[t]["iou"])
    test = run(model, "test", sorted({0.50, best_t}))
    res = {"encoder": ENCODER, "val_best_threshold": best_t, "val_iou_tta": val[best_t]["iou"],
           "test_tta_t050": test[0.50], "test_tta_best_threshold": test[best_t]}
    (RUNS / "metrics_tta.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
