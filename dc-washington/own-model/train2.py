"""Version 2 of the own building model: DC + Netherlands, more weight on large roofs, wider context.
Starts from best.pt, writes to model2 (version 1 is kept). Christchurch is never used."""
import csv, glob, json, os, random, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch, albumentations as A
from shapely.geometry import shape
from torch.utils.data import DataLoader, WeightedRandomSampler
import train
from train import B, OUT, CROP, BATCH, Tiles, dice, net

OUT2 = B + r"\model2"
EPOCHS = 30
train.BOXES.update({r["id"]: [float(r[k]) for k in ("x0", "y0", "x1", "y1")]
                    for r in csv.DictReader(open(B + r"\nl_list.csv"))})


class Mixed(Tiles):
    def __init__(self, split):
        super().__init__(split)
        self.files += sorted(p for p in glob.glob(B + rf"\nl_train\{split}\*.jpg") if os.path.exists(p[:-4] + ".geojson"))
        if split == "train":
            # scale down to 0.45 so that a 512 px crop can see up to 170 m of a large roof
            self.tf = A.Compose([A.RandomScale((-0.55, 0.3), p=0.8), A.PadIfNeeded(CROP, CROP),
                                 A.RandomCrop(CROP, CROP), A.HorizontalFlip(), A.VerticalFlip(), A.RandomRotate90(),
                                 A.RandomBrightnessContrast(0.3, 0.3, p=0.7), A.HueSaturationValue(15, 30, 15, p=0.6),
                                 A.RandomGamma((80, 120), p=0.3), A.GaussianBlur(blur_limit=3, p=0.2)])


def weight(path):
    feats = json.load(open(path[:-4] + ".geojson", encoding="utf-8-sig"))["features"]
    big = max((shape(f["geometry"]).area for f in feats if f.get("geometry")), default=0)
    return 2.5 if big > 2000 else 1.0


if __name__ == "__main__":
    os.makedirs(OUT2, exist_ok=True)
    torch.manual_seed(42); random.seed(42); np.random.seed(42)
    tr, va = Mixed("train"), Mixed("val")
    w = [weight(f) for f in tr.files]
    print("train", len(tr), "val", len(va), "large-roof tiles", sum(x > 1 for x in w), flush=True)
    dl = DataLoader(tr, BATCH, sampler=WeightedRandomSampler(w, len(w)), num_workers=4, drop_last=True,
                    persistent_workers=True, pin_memory=True)
    vl = DataLoader(va, 2, num_workers=2, persistent_workers=True)
    model = net(False).cuda()
    model.load_state_dict(torch.load(OUT + r"\best.pt"))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-4, epochs=EPOCHS, steps_per_epoch=len(dl), pct_start=0.05)
    scaler = torch.amp.GradScaler()
    bce = torch.nn.BCEWithLogitsLoss()

    def validate():
        model.eval()
        c = {"dc": [0, 0, 0], "nl": [0, 0, 0]}
        i = 0
        with torch.no_grad(), torch.autocast("cuda"):
            for x, y in vl:
                p = model(x.cuda())[:, 0] > 0
                t = y[:, 0].cuda() > 0.5
                for k in range(len(x)):
                    s = c["nl" if "nl_train" in va.files[i] else "dc"]
                    s[0] += (p[k] & t[k]).sum().item(); s[1] += (p[k] & ~t[k]).sum().item(); s[2] += (~p[k] & t[k]).sum().item()
                    i += 1
        return {k: v[0] / max(sum(v), 1) for k, v in c.items()}

    s = validate()
    print(f"start (version 1) val_iou dc {s['dc']:.4f} nl {s['nl']:.4f}", flush=True)
    best = 0
    for ep in range(EPOCHS):
        t0, total = time.time(), 0
        model.train()
        for x, y in dl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda"):
                out = model(x)
                loss = bce(out, y) + dice(out.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            total += loss.item()
        s = validate()
        score = (s["dc"] + s["nl"]) / 2
        if score > best:
            best = score
            torch.save(model.state_dict(), OUT2 + r"\best.pt")
        print(f"epoch {ep+1}/{EPOCHS} loss {total/len(dl):.4f} val_iou dc {s['dc']:.4f} nl {s['nl']:.4f} best {best:.4f} {time.time()-t0:.0f}s", flush=True)
    print("DONE", flush=True)
