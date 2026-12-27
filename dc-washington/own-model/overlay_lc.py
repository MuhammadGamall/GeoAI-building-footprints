"""Sample overlays of BUNYAN Land on bank images (never seen in training). Fixed centre crops, not picked by result."""
import glob, io, os
import numpy as np, torch, cv2, rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from train_lc import B, MEAN, STD, NAMES, net

OUT = B + r"\out\lc"
COL = [(230, 60, 60), (150, 150, 160), (225, 180, 100), (40, 120, 230), (20, 140, 60), (130, 210, 90), (240, 220, 60), (210, 90, 220)]
FOLDERS = ["ch_zurich_city", "ch_valais_farms_solar", "nz_christchurch_city", "dc_residential", "dc_construction", "nl_greenhouses"]


def crop(folder, metres=300):
    fs = sorted(f for f in glob.glob(B + "\\images\\" + folder + "\\*") if f.lower().endswith((".tif", ".tiff", ".jpg")))
    f = fs[len(fs) // 2]
    with rasterio.open(f) as s:
        res = abs(s.transform.a)
        if s.crs is not None and s.crs.is_geographic:
            res *= 111320
        if res < 0.01 or res > 2:
            res = 0.15
        n = int(min(metres / res, s.width, s.height))
        out = int(round(n * res / 0.2))
        a = s.read([1, 2, 3], window=Window((s.width - n) // 2, (s.height - n) // 2, n, n), out_shape=(3, out, out),
                   resampling=Resampling.average)
    return np.ascontiguousarray(np.moveaxis(a, 0, -1)), os.path.basename(f), res


@torch.no_grad()
def predict(model, img, win=512, step=256):
    h0, w0 = img.shape[:2]
    img = np.pad(img, ((0, max(0, win - h0)), (0, max(0, win - w0)), (0, 0)), mode="reflect")
    h, w = img.shape[:2]
    x = torch.from_numpy(((img.astype("float32") / 255 - MEAN) / STD).transpose(2, 0, 1).copy())[None]
    acc = torch.zeros(len(NAMES), h, w)
    wt = torch.from_numpy(np.outer(np.hanning(win + 2)[1:-1], np.hanning(win + 2)[1:-1]).astype("float32")) + 1e-3
    for y in sorted({min(v, h - win) for v in range(0, h, step)}):
        for x0 in sorted({min(v, w - win) for v in range(0, w, step)}):
            t = x[:, :, y:y + win, x0:x0 + win].cuda()
            with torch.autocast("cuda"):
                p = (model(t).float().softmax(1) + model(t.flip(3)).float().softmax(1).flip(3)) / 2
            acc[:, y:y + win, x0:x0 + win] += p[0].cpu() * wt
    return acc.argmax(0).numpy()[:h0, :w0]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    model = net()
    model.load_state_dict(torch.load(B + r"\model_lc\best.pt"))
    model.cuda().eval()
    for folder in FOLDERS:
        try:
            img, name, res = crop(folder)
            lab = predict(model, img)
            colour = np.array(COL, "uint8")[lab]
            over = (img * 0.5 + colour * 0.5).astype("uint8")
            side = 900
            a, b = (cv2.resize(v[..., ::-1], (side, side), interpolation=cv2.INTER_AREA) for v in (img, over))
            pic = np.hstack([a, np.full((side, 10, 3), 255, np.uint8), b])
            bar = np.full((60, pic.shape[1], 3), 25, np.uint8)
            x = 12
            for n, c in zip(NAMES, COL):
                cv2.rectangle(bar, (x, 18), (x + 26, 44), c[::-1], -1)
                cv2.putText(bar, n, (x + 34, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
                x += 34 + 22 * len(n) // 2 + 60
            cv2.imwrite(OUT + "\\" + folder + ".jpg", np.vstack([pic, bar]), [cv2.IMWRITE_JPEG_QUALITY, 88])
            share = {n: round(float((lab == i).mean()), 3) for i, n in enumerate(NAMES) if (lab == i).mean() > 0.01}
            print(folder, name, "res", round(res, 3), share, flush=True)
        except Exception as e:
            print(folder, "FAILED", repr(e), flush=True)
    print("DONE")
