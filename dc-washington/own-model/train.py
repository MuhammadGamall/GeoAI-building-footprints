"""Own building model: U-Net (EfficientNet-B5), two outputs (building, building edge).
Data: DC 2023 orthophoto at 0.15 m + DC Planimetrics building polygons (both CC BY 4.0).
The American University Park test area is never used here."""
import csv, glob, json, os, random, sys, time, warnings
warnings.filterwarnings('ignore', message='Dataset has no geotransform')
import numpy as np, rasterio, torch, albumentations as A
import segmentation_models_pytorch as smp
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from shapely.geometry import shape
from torch.utils.data import DataLoader, Dataset

B = r"D:\geoai\bank"
OUT = B + r"\model"
CROP, BATCH, EPOCHS = 512, 4, 60
MEAN, STD = np.array([0.485, 0.456, 0.406], "float32"), np.array([0.229, 0.224, 0.225], "float32")
BOXES = {r["id"]: [float(r[k]) for k in ("x0", "y0", "x1", "y1")] for r in csv.DictReader(open(B + r"\train_list.csv"))}


def load(path):
    with rasterio.open(path) as s:
        img = np.moveaxis(s.read([1, 2, 3]), 0, -1)
    key = os.path.splitext(os.path.basename(path))[0]
    h, w = img.shape[:2]
    T = from_bounds(*BOXES[key], w, h)
    feats = json.load(open(path[:-4] + ".geojson", encoding="utf-8-sig"))["features"]
    polys = [shape(f["geometry"]) for f in feats if f.get("geometry")]
    fill = rasterize([(p, 1) for p in polys], out_shape=(h, w), transform=T, dtype="uint8")
    edge = rasterize([(p.boundary.buffer(0.3), 1) for p in polys], out_shape=(h, w), transform=T, dtype="uint8")
    return img, np.dstack([fill, edge])


class Tiles(Dataset):
    def __init__(self, split):
        self.files = sorted(p for p in glob.glob(B + rf"\dc_train\{split}\*.jpg") if os.path.exists(p[:-4] + ".geojson"))
        if split == "train":
            self.tf = A.Compose([A.RandomScale((-0.3, 0.3), p=0.7), A.PadIfNeeded(CROP, CROP),
                                 A.RandomCrop(CROP, CROP), A.HorizontalFlip(), A.VerticalFlip(), A.RandomRotate90(),
                                 A.RandomBrightnessContrast(0.25, 0.25, p=0.7), A.HueSaturationValue(12, 25, 12, p=0.5),
                                 A.GaussianBlur(blur_limit=3, p=0.15)])
        else:
            self.tf = A.Compose([A.CenterCrop(1024, 1024)])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img, m = load(self.files[i])
        a = self.tf(image=img, mask=m)
        x = (a["image"].astype("float32") / 255 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(a["mask"].transpose(2, 0, 1).copy()).float()


def dice(logit, y):
    p = logit.sigmoid()
    inter = (p * y).sum((0, 2, 3))
    return 1 - ((2 * inter + 1) / (p.sum((0, 2, 3)) + y.sum((0, 2, 3)) + 1)).mean()


def net(pretrained=True):
    return smp.Unet("efficientnet-b5", encoder_weights="imagenet" if pretrained else None, classes=2)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(42); random.seed(42); np.random.seed(42)
    tr, va = Tiles("train"), Tiles("val")
    import warnings; print("train", len(tr), "val", len(va), flush=True)
    dl = DataLoader(tr, BATCH, shuffle=True, num_workers=4, drop_last=True, persistent_workers=True, pin_memory=True)
    vl = DataLoader(va, 2, num_workers=2, persistent_workers=True)
    model = net().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-4, epochs=EPOCHS, steps_per_epoch=len(dl), pct_start=0.05)
    scaler = torch.amp.GradScaler()
    bce = torch.nn.BCEWithLogitsLoss()
    best, start = 0, 0
    last = OUT + r"\last.pt"
    if os.path.exists(last):
        c = torch.load(last)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sch.load_state_dict(c["sch"])
        best, start = c["best"], c["epoch"] + 1
    for ep in range(start, EPOCHS):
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
        model.eval()
        tp = fp = fn = 0
        with torch.no_grad(), torch.autocast("cuda"):
            for x, y in vl:
                p = model(x.cuda())[:, 0] > 0
                t = y[:, 0].cuda() > 0.5
                tp += (p & t).sum().item(); fp += (p & ~t).sum().item(); fn += (~p & t).sum().item()
        iou = tp / max(tp + fp + fn, 1)
        if iou > best:
            best = iou
            torch.save(model.state_dict(), OUT + r"\best.pt")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), best=best, epoch=ep), last)
        print(f"epoch {ep+1}/{EPOCHS} loss {total/len(dl):.4f} val_iou {iou:.4f} best {best:.4f} {time.time()-t0:.0f}s", flush=True)
    print("DONE", flush=True)

