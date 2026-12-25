"""Project-wide settings. Everything else reads its paths and parameters from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work"            # downloads and intermediate rasters (git-ignored)
OUT = ROOT / "outputs"          # final layers and tables (git-ignored, large)
WEB_DATA = ROOT / "web" / "data"  # small, web-ready exports (committed)

# Riyadh city: union of the OSM sub-municipalities (admin_level 9) inside Riyadh governorate.
SEARCH_BBOX = (46.3, 24.3, 47.2, 25.2)          # lon_min, lat_min, lon_max, lat_max
GOVERNORATE_OSM_ID = 12423679                   # "Riyadh governorate" relation
CRS = "EPSG:32638"                              # UTM 38N, metres
RES = 10                                        # Sentinel-2 native resolution for B02/B03/B04/B08

YEARS = list(range(2019, 2027))                 # 2026 is a partial year (to the latest scene)
S2_COLLECTION = "sentinel-2-l2a"
S2_BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
S2_MAX_CLOUD = 20                               # scene-level cloud filter, percent
S2_SCENES_PER_YEAR = 12                         # least-cloudy date of each month (Riyadh skies are clear)
LULC_COLLECTION = "io-lulc-annual-v02"          # Esri/Impact Observatory 10 m annual land cover (CC BY 4.0)

USER_AGENT = "riyadh-geoai-portfolio/0.1 (github.com/MuhammadGamall)"
OVERPASS = "https://overpass-api.de/api/interpreter"

for p in (WORK, OUT, WEB_DATA):
    p.mkdir(parents=True, exist_ok=True)
