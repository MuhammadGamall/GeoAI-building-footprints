"""Train U-Net (ResNet34) on the WHU aerial building dataset. Resumes from last.pt if present."""
import argparse
import csv
import ctypes
import sys
import time

import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

from common import RUNS, Buildings, Metrics, build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    if sys.platform == "win32":  # keep the PC awake only while this process runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    torch.manual_seed(42)
    RUNS.mkdir(parents=True, exist_ok=True)
    kw = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=True,
              persistent_workers=args.workers > 0)
    train = DataLoader(Buildings("train", augment=True), shuffle=True, drop_last=True, **kw)
    val = DataLoader(Buildings("val"), **kw)
    print(f"train tiles={len(train.dataset)} val tiles={len(val.dataset)}", flush=True)

    model = build_model().cuda()
    bce = torch.nn.BCEWithLogitsLoss()
    dice = smp.losses.DiceLoss(mode="binary")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                              steps_per_epoch=len(train))
    scaler = torch.amp.GradScaler("cuda")
    start, best = 0, 0.0

    last = RUNS / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cuda", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sch.load_state_dict(ck["sch"])
        scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed at epoch {start + 1}", flush=True)

    log = RUNS / "history.csv"
    if not log.exists():
        log.write_text("epoch,loss,val_iou,val_f1,precision,recall,minutes\n")

    for epoch in range(start, args.epochs):
        t0, total = time.time(), 0.0
        model.train()
        for x, y in train:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                out = model(x)
                loss = bce(out, y) + dice(out, y)
            scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale:  # optimizer step was not skipped
                sch.step()
            total += loss.item()

        model.eval()
        m = Metrics()
        with torch.no_grad(), torch.autocast("cuda"):
            for x, y in val:
                m.update(model(x.cuda(non_blocking=True)), y.cuda(non_blocking=True))
        r = m.result()
        mins = (time.time() - t0) / 60
        print(f"epoch {epoch + 1}/{args.epochs} loss={total / len(train):.4f} "
              f"val_iou={r['iou']:.4f} val_f1={r['f1']:.4f} {mins:.1f} min", flush=True)
        with log.open("a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, total / len(train), r["iou"], r["f1"],
                                    r["precision"], r["recall"], round(mins, 2)])
        if r["iou"] > best:
            best = r["iou"]
            torch.save(model.state_dict(), RUNS / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best}, last)
    print(f"DONE best_val_iou={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
