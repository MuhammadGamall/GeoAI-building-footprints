"""Evaluate best.pt on the held-out test split and save metrics.json."""
import json

import torch
from torch.utils.data import DataLoader

from common import RUNS, Buildings, Metrics, build_model


def main():
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(RUNS / "best.pt", map_location="cpu", weights_only=True))
    model.cuda().eval()
    dl = DataLoader(Buildings("test"), batch_size=12, num_workers=6, pin_memory=True)
    m = Metrics()
    with torch.no_grad(), torch.autocast("cuda"):
        for x, y in dl:
            m.update(model(x.cuda()), y.cuda())
    res = {**m.result(), "test_tiles": len(dl.dataset), "threshold": 0.5}
    (RUNS / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
