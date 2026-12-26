import json, glob, numpy as np, rasterio, cv2
from rasterio.features import rasterize
from rasterio.transform import from_origin
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import shape
base = r"D:\geoai\dc"
with rasterio.open(base + r"\rgbn2023.tif") as s:
    a = s.read(); T = s.transform
rgb = np.ascontiguousarray(np.moveaxis(a[:3], 0, 2))
H, W = rgb.shape[:2]
sc = json.load(open(base + r"\out\scores.json"))
NAVY, INK = (20, 60, 110), (25, 25, 30)


def F(sz, b=False):
    return ImageFont.truetype(r"C:\Windows\Fonts\%s" % ("segoeuib.ttf" if b else "segoeui.ttf"), sz)


def load(files):
    return [shape(ft["geometry"]) for f in files for ft in json.load(open(f, encoding="utf-8-sig"))["features"] if ft.get("geometry")]


def draw(img, geoms, color, fill=0.28, th=3):
    inv = ~T
    over, out = img.copy(), img.copy()
    rings = []
    for g in geoms:
        for p in getattr(g, "geoms", [g]):
            if p.geom_type != "Polygon":
                continue
            pts = np.array([inv * (x, y) for x, y, *_ in p.exterior.coords], np.int32)
            rings.append(pts)
    for r in rings:
        cv2.fillPoly(over, [r], color)
    out = cv2.addWeighted(over, fill, out, 1 - fill, 0)
    cv2.polylines(out, rings, True, color, th, cv2.LINE_AA)
    return out


def card(name, title, sub, panels, foot, window, size=1000):
    x, y, n = window
    pad, top, bot = 36, 190, 130
    w = pad + len(panels) * (size + pad)
    c = Image.new("RGB", (w, top + size + bot), (250, 250, 248))
    d = ImageDraw.Draw(c)
    d.rectangle([0, 0, w, 14], fill=NAVY)
    d.text((pad, 40), title, font=F(62, True), fill=INK)
    d.text((pad, 122), sub, font=F(32), fill=(90, 90, 100))
    for i, (lab, img) in enumerate(panels):
        px = pad + i * (size + pad)
        c.paste(Image.fromarray(img[y:y + n, x:x + n]).resize((size, size), Image.LANCZOS), (px, top))
        d.rectangle([px, top, px + d.textlength(lab, font=F(32, True)) + 32, top + 54], fill=(255, 255, 255))
        d.text((px + 16, top + 6), lab, font=F(32, True), fill=INK)
    d.text((pad, top + size + 22), foot, font=F(34, True), fill=NAVY)
    d.text((pad, top + size + 76), "Imagery and reference data: District of Columbia (OCTO), open data, CC BY 4.0. Area: American University Park, Washington, DC.",
           font=F(24), fill=(110, 110, 120))
    c.save(base + rf"\out\{name}.png")
    print(name, c.size, flush=True)


WIN = (4400, 2200, 2000)
ref = load(glob.glob(base + r"\ref_buildings_*.geojson"))
det = load([base + r"\out\bld_15.geojson"])
m = sc["bld_15|all"]
card("01_buildings", "Building footprint extraction", "Pretrained deep learning model in ArcGIS Pro on 8 cm aerial imagery (2023)",
     [("Imagery", rgb), ("Official footprints", draw(rgb, ref, (0, 200, 255))), ("Model detections", draw(rgb, det, (255, 60, 60)))],
     "Whole 640 x 640 m test area: pixel F1 %.2f  |  building-level F1 %.2f (precision %.2f, recall %.2f)" % (
         m["pixel"]["f1"], m["object"]["f1"], m["object"]["p"], m["object"]["r"]), WIN)

with rasterio.open(base + r"\out\roads_30.tif") as s:
    rm = s.read(1, out_shape=(H, W)); nd = s.nodata
rm = (rm > 0) & (rm != nd if nd is not None else True)
roadref = load(glob.glob(base + r"\ref_roads_*.geojson"))
ov = rgb.copy(); ov[rm] = (ov[rm] * 0.45 + np.array([255, 60, 60]) * 0.55).astype("uint8")
r = sc["roads_30.tif"]
card("02_roads", "Road surface extraction", "Pretrained deep learning model in ArcGIS Pro on 8 cm aerial imagery (2023)",
     [("Imagery", rgb), ("Official road polygons", draw(rgb, roadref, (0, 200, 255))), ("Model detections", ov)],
     "Whole test area: pixel F1 %.2f  |  IoU %.2f" % (r["f1"], r["iou"]), (3000, 3000, 4000))

with rasterio.open(base + r"\ndsm2024.tif") as s:
    nds = cv2.resize(s.read(1), (W, H), interpolation=cv2.INTER_LINEAR)
red, nir = a[0].astype("float32"), a[3].astype("float32")
ndvi = (nir - red) / (nir + red + 1e-6)
bm = rasterize([(g, 1) for g in ref], out_shape=(H, W), transform=T, dtype="uint8").astype(bool)
veg = (ndvi > 0.2) & ~bm
low, high = veg & (nds < 2), veg & (nds >= 2)
g = rgb.copy()
for mask, col in ((low, (170, 230, 60)), (high, (0, 130, 60))):
    g[mask] = (g[mask] * 0.35 + np.array(col) * 0.65).astype("uint8")
nv = cv2.applyColorMap(((np.clip(ndvi, -0.2, 0.8) + 0.2) * 255).astype("uint8"), cv2.COLORMAP_SUMMER)[..., ::-1].copy()
card("03_green", "Green cover: trees and grass separated", "NDVI from the near-infrared band, combined with LiDAR height (2024)",
     [("Imagery", rgb), ("NDVI", nv), ("Low vegetation (light) / tall vegetation (dark)", g)],
     "Test area: low vegetation %.0f%%  |  tall vegetation %.0f%%  (May 2023 imagery; buildings masked with official footprints; not validated)" % (
         100 * low.mean(), 100 * high.mean()), WIN)

car = load([base + r"\out\car.geojson"])
card("04_cars", "Vehicle detection", "Pretrained deep learning model in ArcGIS Pro on 8 cm aerial imagery (2023)",
     [("Imagery", rgb), ("Model detections", draw(rgb, car, (255, 210, 0), 0.2, 4))],
     "%d vehicles detected in the 640 x 640 m test area (no official reference; count not validated)" % len(car), (4000, 2000, 2200), 1200)

