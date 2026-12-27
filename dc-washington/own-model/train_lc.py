"""BUNYAN Land: 8-class land cover from IGN FLAIR 0.2 m (Licence Ouverte 2.0). Encoder starts from BUNYAN.
Test departments (test_*.zip) are never used for training or choosing."""
import glob, io, json, os, random, sys, time, warnings, zipfile
warnings.filterwarnings("ignore")
import numpy as np, torch, rasterio, albumentations as A
from torch.utils.data import DataLoader, Dataset
import segmentation_models_pytorch as smp

B = r"D:\geoai\bank"
F, OUT = B + r"\flair", B + r"\model_lc"
NAMES = ["building", "paved", "bare_land", "water", "trees", "grass", "farmland", "greenhouse"]
LUT = np.full(256, 255, "uint8")
for k, ids in enumerate(([1], [3], [2, 4], [5, 13], [6, 7, 8, 16, 17], [10], [9, 11, 12], [18])):
    LUT[ids] = k
VAL_ZIP = "train_D049_2020.zip"
MEAN, STD = np.array([0.485, 0.456, 0.406], "float32"), np.array([0.229, 0.224, 0.225], "float32")
CROP, BATCH, EPOCHS, PER_EPOCH = 448, 6, 24, 4200


def index(zips):
    out = []
    for z in zips:
        names = set(zipfile.ZipFile(z).namelist())
        for n in sorted(names):
            if n.startswith("aerial/") and n.endswith(".tif"):
                m = n.replace("aerial/", "labels/").replace("IMG_", "MSK_")
                if m in names:
                    out.append((z, n, m))
    return out


class Patches(Dataset):
    def __init__(self, items, train):
        self.items, self.train, self.zips = items, train, {}
        self.tf = A.Compose([A.RandomScale((-0.4, 0.5), p=0.8), A.PadIfNeeded(CROP, CROP, fill_mask=255),
                             A.RandomCrop(CROP, CROP), A.HorizontalFlip(), A.VerticalFlip(), A.RandomRotate90(),
                             A.RandomBrightnessContrast(0.3, 0.3, p=0.7), A.HueSaturationValue(15, 30, 15, p=0.6),
                             A.RandomGamma((75, 125), p=0.3), A.GaussianBlur(blur_limit=5, p=0.2),
                             A.ImageCompression(p=0.2)]) if train else None

    def __len__(self):
        return len(self.items)

    def read(self, z, n, bands):
        if z not in self.zips:
            self.zips[z] = zipfile.ZipFile(z)
        with rasterio.open(io.BytesIO(self.zips[z].read(n))) as s:
            return s.read(bands)

    def __getitem__(self, i):
        z, n, m = self.items[i]
        img = np.moveaxis(self.read(z, n, [1, 2, 3]), 0, -1)
        msk = LUT[self.read(z, m, 1)]
        if self.tf:
            a = self.tf(image=np.ascontiguousarray(img), mask=msk)
            img, msk = a["image"], a["mask"]
        x = (img.astype("float32") / 255 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(msk.copy()).long()


def net():
    return smp.Unet("efficientnet-b5", encoder_weights=None, classes=len(NAMES))


@torch.no_grad()
def confusion(model, loader):
    k = len(NAMES)
    cm = torch.zeros(k * k, dtype=torch.long, device="cuda")
    model.eval()
    for x, y in loader:
        with torch.autocast("cuda"):
            p = model(x.cuda()).argmax(1)
        y = y.cuda()
        ok = y != 255
        cm += torch.bincount(y[ok] * k + p[ok], minlength=k * k)
    return cm.reshape(k, k).double().cpu().numpy()


def iou(cm):
    d = np.diag(cm)
    return d / np.maximum(cm.sum(0) + cm.sum(1) - d, 1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(5); random.seed(5); np.random.seed(5)
    train_zips = [z for z in sorted(glob.glob(F + r"\train_*.zip")) if not z.endswith(VAL_ZIP)]
    tr = index(train_zips)
    va = index([F + "\\" + VAL_ZIP])
    va = random.sample(va, min(400, len(va)))
    print("train", len(tr), "from", len(train_zips), "departments, val", len(va), flush=True)
    dl = DataLoader(Patches(tr, True), BATCH, sampler=torch.utils.data.RandomSampler(tr, replacement=True, num_samples=PER_EPOCH),
                    num_workers=4, drop_last=True, persistent_workers=True, pin_memory=True)
    vl = DataLoader(Patches(va, False), 4, num_workers=2, persistent_workers=True)
    model = net()
    old = torch.load(B + r"\model3\best.pt", map_location="cpu")
    miss = model.load_state_dict({k: v for k, v in old.items() if k.startswith("encoder.")}, strict=False)
    print("encoder from BUNYAN, unexpected", len(miss.unexpected_keys), flush=True)
    model.cuda()
    ema = net().cuda().eval()
    ema.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, epochs=EPOCHS, steps_per_epoch=len(dl), pct_start=0.08)
    scaler = torch.amp.GradScaler()
    ce = torch.nn.CrossEntropyLoss(ignore_index=255)
    best = 0
    for ep in range(EPOCHS):
        t0, total = time.time(), 0
        model.train()
        for x, y in dl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda"):
                out = model(x)
            out = out.float()
            ok = (y != 255)
            p = out.softmax(1) * ok[:, None]
            t = torch.nn.functional.one_hot(torch.where(ok, y, 0), len(NAMES)).permute(0, 3, 1, 2).float() * ok[:, None]
            inter, den = (p * t).sum((0, 2, 3)), (p + t).sum((0, 2, 3))
            present = t.sum((0, 2, 3)) > 0
            loss = ce(out, y) + 1 - ((2 * inter + 1) / (den + 1))[present].mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            total += loss.item()
            with torch.no_grad():
                for e, m in zip(ema.state_dict().values(), model.state_dict().values()):
                    if e.dtype.is_floating_point:
                        e.lerp_(m, 0.004)
                    else:
                        e.copy_(m)
        s = iou(confusion(ema, vl))
        score = float(s.mean())
        if score > best:
            best = score
            torch.save(ema.state_dict(), OUT + r"\best.pt")
        print(f"epoch {ep+1}/{EPOCHS} loss {total/len(dl):.4f} miou {score:.4f} best {best:.4f} "
              + " ".join(f"{n} {v:.3f}" for n, v in zip(NAMES, s)) + f" {time.time()-t0:.0f}s", flush=True)
    model.load_state_dict(torch.load(OUT + r"\best.pt"))
    te = index(sorted(glob.glob(F + r"\test_*.zip")))
    cm = confusion(model, DataLoader(Patches(te, False), 4, num_workers=2))
    res = dict(test_patches=len(te), miou=float(iou(cm).mean()), overall_accuracy=float(np.diag(cm).sum() / cm.sum()),
               iou=dict(zip(NAMES, iou(cm).round(4).tolist())))
    json.dump(res, open(OUT + r"\test.json", "w"), indent=1)
    print("TEST", res, flush=True)
    print("DONE", flush=True)
