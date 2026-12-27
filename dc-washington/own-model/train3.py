"""BUNYAN v3: DC + Netherlands + France, weight averaging (EMA), starts from version 2.
No New Zealand data is used: Christchurch and Wellington are test cities only."""
import copy, csv, glob, os, random, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch, albumentations as A
from torch.utils.data import DataLoader, WeightedRandomSampler
import train
from train import B, CROP, BATCH, Tiles, dice, net
from train2 import Mixed, weight

OUT3 = B + r"\model3"
EPOCHS = 36
train.BOXES.update({r["id"]: [float(r[k]) for k in ("x0", "y0", "x1", "y1")]
                    for r in csv.DictReader(open(B + r"\fr_list.csv"))})


class All(Mixed):
    def __init__(self, split):
        super().__init__(split)
        self.files += sorted(p for p in glob.glob(B + rf"\fr_train\{split}\*.jpg") if os.path.exists(p[:-4] + ".geojson"))
        if split == "train":
            self.tf = A.Compose([A.RandomScale((-0.6, 0.35), p=0.8), A.PadIfNeeded(CROP, CROP),
                                 A.RandomCrop(CROP, CROP), A.HorizontalFlip(), A.VerticalFlip(), A.RandomRotate90(),
                                 A.RandomBrightnessContrast(0.3, 0.3, p=0.7), A.HueSaturationValue(15, 30, 15, p=0.6),
                                 A.RandomGamma((75, 125), p=0.3), A.GaussianBlur(blur_limit=5, p=0.2),
                                 A.ImageCompression(p=0.2)])


def region(path):
    return "nl" if "nl_train" in path else "fr" if "fr_train" in path else "dc"


if __name__ == "__main__":
    os.makedirs(OUT3, exist_ok=True)
    torch.manual_seed(7); random.seed(7); np.random.seed(7)
    tr, va = All("train"), All("val")
    w = [weight(f) for f in tr.files]
    print("train", len(tr), {r: sum(region(f) == r for f in tr.files) for r in ("dc", "nl", "fr")}, "val", len(va), flush=True)
    dl = DataLoader(tr, BATCH, sampler=WeightedRandomSampler(w, len(w)), num_workers=4, drop_last=True,
                    persistent_workers=True, pin_memory=True)
    vl = DataLoader(va, 2, num_workers=2, persistent_workers=True)
    model = net(False).cuda()
    model.load_state_dict(torch.load(B + r"\model2\best.pt"))
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-4, epochs=EPOCHS, steps_per_epoch=len(dl), pct_start=0.05)
    scaler = torch.amp.GradScaler()
    bce = torch.nn.BCEWithLogitsLoss()

    def validate(m):
        c = {r: [0, 0, 0] for r in ("dc", "nl", "fr")}
        i = 0
        with torch.no_grad(), torch.autocast("cuda"):
            for x, y in vl:
                p = m(x.cuda())[:, 0] > 0
                t = y[:, 0].cuda() > 0.5
                for k in range(len(x)):
                    s = c[region(va.files[i])]
                    s[0] += (p[k] & t[k]).sum().item(); s[1] += (p[k] & ~t[k]).sum().item(); s[2] += (~p[k] & t[k]).sum().item()
                    i += 1
        return {k: v[0] / max(sum(v), 1) for k, v in c.items()}

    fmt = lambda s: " ".join(f"{k} {v:.4f}" for k, v in s.items())
    print("start (version 2) val_iou", fmt(validate(ema)), flush=True)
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
            with torch.no_grad():
                for e, m in zip(ema.state_dict().values(), model.state_dict().values()):
                    if e.dtype.is_floating_point:
                        e.lerp_(m, 0.002)
                    else:
                        e.copy_(m)
        s = validate(ema)
        score = sum(s.values()) / 3
        if score > best:
            best = score
            torch.save(ema.state_dict(), OUT3 + r"\best.pt")
        print(f"epoch {ep+1}/{EPOCHS} loss {total/len(dl):.4f} val_iou {fmt(s)} best {best:.4f} {time.time()-t0:.0f}s", flush=True)
    print("DONE", flush=True)
