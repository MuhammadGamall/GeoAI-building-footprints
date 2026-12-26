"""4:5 slides for the Al-Kharj farm mapping."""
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = r"D:\geoai\farms\out"
W, H, M, P = 2160, 2700, 80, 2000
BG, FG, MUTED, CYAN = (11, 16, 24), (245, 248, 252), (140, 155, 175), (0, 229, 255)


def font(size, bold=False):
    return ImageFont.truetype(r"C:\Windows\Fonts\%s" % ("segoeuib.ttf" if bold else "segoeui.ttf"), size)


def main():
    st = json.load(open(f"{OUT}/stats.json"))
    data = {y: np.load(f"{OUT}/{y}.npz") for y in ("2019", "2026")}
    hi = np.percentile(data["2026"]["rgb"][data["2026"]["rgb"] > 0], 99)
    mask = data["2019"]["mask"] | data["2026"]["mask"]
    h, w = mask.shape
    side = 1500                                     # 15 x 15 km window with the most irrigated land
    dens = cv2.boxFilter(mask.astype(np.float32), -1, (side, side))
    half = side // 2
    cy, cx = np.unravel_index(np.argmax(dens[half:h - half, half:w - half]), (h - side, w - side))
    for year, z in data.items():
        rgb = np.clip(z["rgb"][cy:cy + side, cx:cx + side] / hi, 0, 1) ** 0.85 * 255
        img = cv2.resize(rgb.astype(np.uint8), (P, P), interpolation=cv2.INTER_LANCZOS4)
        k = P / side
        n = 0
        for x, y, r in z["circles"]:
            if 0 <= x - cx < side and 0 <= y - cy < side:
                cv2.circle(img, (int((x - cx) * k), int((y - cy) * k)), int(r * k), CYAN, 3, cv2.LINE_AA)
                n += 1
        c = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(c)
        d.text((M, 62), "GeoAI  |  IRRIGATED FARM MONITORING", font=font(42, True), fill=CYAN)
        d.text((M, 122), f"Al-Kharj, Saudi Arabia  |  {year}", font=font(84, True), fill=FG)
        d.text((M, 240), "Sentinel-2 (10 m), yearly maximum NDVI  |  15 x 15 km window, centre pivots circled",
               font=font(40), fill=MUTED)
        c.paste(Image.fromarray(img), (M, 330))
        s = st[year]
        for i, (v, label) in enumerate([(f"{s['irrigated_km2']:.0f} km2", "irrigated land, full area"),
                                        (f"{s['pivots']}", "pivot circles found"),
                                        (f"{n}", "of them in this window")]):
            d.text((M + i * 680, 2375), v, font=font(92, True), fill=CYAN)
            d.text((M + i * 680, 2495), label, font=font(36), fill=MUTED)
        d.text((M, 2585), f"Full study area: {s['aoi_km2']:.0f} km2. Rule-based detection, not yet validated "
               "against a field reference.", font=font(29), fill=MUTED)
        d.text((M, 2630), f"Contains modified Copernicus Sentinel data {year}  |  Mohamed Gamal",
               font=font(29), fill=MUTED)
        c.save(f"{OUT}/alkharj_{year}.png")
        print(year, n)


if __name__ == "__main__":
    main()
