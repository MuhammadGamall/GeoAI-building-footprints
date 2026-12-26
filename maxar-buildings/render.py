"""LinkedIn-ready 4:5 slides: satellite, reference, AI detection and a split cover."""
import json

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont, ImageFilter

OUT = r"D:\geoai\maxar\out"
POSTS = r"D:\geoai\maxar\posts"
W, H, M, P = 2160, 2700, 80, 2000
BG, FG, MUTED = (11, 16, 24), (245, 248, 252), (140, 155, 175)
CYAN, AMBER = (0, 229, 255), (255, 176, 32)
CITY = {"marrakech": ("Marrakech, Morocco", "28 March 2023", "0.31 m source"),
        "stpete": ("St. Petersburg, Florida, USA", "3 June 2024", "0.37 m source")}


def font(size, bold=False):
    return ImageFont.truetype(r"C:\Windows\Fonts\%s" % ("segoeuib.ttf" if bold else "segoeui.ttf"), size)


def district(lonlat):
    try:
        a = requests.get("https://nominatim.openstreetmap.org/reverse",
                         params={"lat": lonlat[1], "lon": lonlat[0], "format": "json", "zoom": 14,
                                 "accept-language": "en"},
                         headers={"User-Agent": "geoai-portfolio"}, timeout=30).json()["address"]
        return next((a[k] for k in ("neighbourhood", "suburb", "city_district", "quarter") if k in a), "")
    except Exception:
        return ""


def overlay(img, mask, color):
    a = np.array(img).astype(np.float32)
    a[mask] = a[mask] * 0.62 + np.array(color) * 0.38
    out = Image.fromarray(a.astype(np.uint8))
    m = Image.fromarray((mask * 255).astype(np.uint8))
    edge = np.array(m.filter(ImageFilter.MaxFilter(3))) > np.array(m.filter(ImageFilter.MinFilter(3)))
    b = np.array(out)
    b[edge] = color
    return Image.fromarray(b)


def slide(panel, title, sub, tag, color, stats, note, path):
    c = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(c)
    d.text((M, 62), tag.upper(), font=font(42, True), fill=color)
    d.text((M, 122), title, font=font(84, True), fill=FG)
    d.text((M, 240), sub, font=font(40), fill=MUTED)
    c.paste(panel.resize((P, P), Image.LANCZOS), (M, 330))
    x = M
    for value, label in stats:
        d.text((x, 2375), value, font=font(92, True), fill=color)
        d.text((x, 2495), label, font=font(36), fill=MUTED)
        x += 500
    d.text((M, 2585), note, font=font(29), fill=MUTED)
    d.text((M, 2630), "Imagery: Maxar Open Data Program, CC BY-NC 4.0  |  Reference: OpenStreetMap and Microsoft "
           "via Overture Maps  |  Mohamed Gamal", font=font(29), fill=MUTED)
    c.save(path, "PNG")


def main():
    import os
    os.makedirs(POSTS, exist_ok=True)
    base = json.load(open(f"{OUT}/report.json"))
    ft = json.load(open(f"{OUT}/report_ft.json"))
    summary = {}
    for key, (city, date, gsd) in CITY.items():
        names = [n for n in ft if n.startswith(key)]
        avg = {k: float(np.mean([ft[n][k] for n in names])) for k in ("iou", "f1", "precision", "recall")}
        before = float(np.mean([base[n]["iou"] for n in names]))
        best = max(names, key=lambda n: ft[n]["iou"])
        area = district(base[best]["center_lonlat"]).encode("ascii", "ignore").decode().replace("Arrondissement de ", "").strip()
        summary[key] = {"before_iou": round(before, 3), "after": {k: round(v, 3) for k, v in avg.items()},
                        "shown": best, "area": area, "shown_iou": ft[best]["iou"]}
        img = Image.open(f"{OUT}/{best}_image.png").convert("RGB")
        z = np.load(f"{OUT}/{best}_masks_ft.npz")
        sub = "  |  ".join(x for x in (area, f"Maxar satellite, {date}", gsd, "460 x 460 m") if x)
        stats = [(f"{avg['iou']:.2f}", "IoU"), (f"{avg['f1']:.2f}", "F1 score"),
                 (f"{avg['precision']:.0%}", "Precision"), (f"{avg['recall']:.0%}", "Recall")]
        note = (f"Scores: average of 4 test areas of this city not used in training (IoU before fine-tuning: "
                f"{before:.2f}). Model: U-Net, EfficientNet-B4.")
        det = overlay(img, z["pred"], CYAN)
        ref = overlay(img, z["truth"], AMBER)
        args = (city, sub)
        slide(img, *args, "1 / Satellite image", FG, stats, note, f"{POSTS}/{key}_1_satellite.png")
        slide(ref, *args, "2 / Reference buildings (open map data)", AMBER, stats, note, f"{POSTS}/{key}_2_reference.png")
        slide(det, *args, "3 / Buildings detected by AI", CYAN, stats, note, f"{POSTS}/{key}_3_detected.png")
        cut = Image.new("L", img.size, 0)
        s = img.size[0]
        ImageDraw.Draw(cut).polygon([(s * 0.62, 0), (s, 0), (s, s), (s * 0.38, s)], fill=255)
        split = Image.composite(det, img, cut)
        ImageDraw.Draw(split).line([(s * 0.62, 0), (s * 0.38, s)], fill=(255, 255, 255), width=5)
        slide(split, *args, "GeoAI building detection  |  image vs AI", CYAN, stats, note, f"{POSTS}/{key}_0_cover.png")
    json.dump(summary, open(f"{POSTS}/summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
