# Riyadh GeoAI: city-scale Earth observation, 2019-2026

An end-to-end GeoAI pipeline that turns eight years of free Sentinel-2 imagery into city-wide
indicators for Riyadh: **built-up growth, new urban development, construction activity,
greenery, buildings and roads**, summarised per district and shown in an interactive web map.

**Live viewer:** https://mohamed-gamal-gis.vercel.app/riyadh/

![Riyadh GeoAI viewer](docs/screenshot_viewer.jpg)

## Results (Riyadh city, 1,410 km², 14 sub-municipalities, 119 mapped districts)

| Indicator | 2019 | 2026* | Change |
| --- | --- | --- | --- |
| Built-up area (U-Net) | 823.6 km² | 884.2 km² | +60.6 km² (+7.4%) |
| Greenery (annual-median NDVI >= 0.25) | 32.2 km² | 48.0 km² | +15.8 km² |
| New urban development (open land -> built, stays built) | - | 56.5 km² in 654 patches | first built 2021-2025 |
| Earthworks / construction activity (>= 1 ha) | - | 146.6 km² in 1,201 patches | flagged 2020-2026 |
| Buildings (Overture) | | 539,041 | |
| Streets for vehicles (Overture) | | 21,031 km | |

\* 2026 is a partial year (composite from the scenes available in December 2026).

**Land-cover model, held-out test** (year 2023, never seen in training; 2.56 km blocks never
trained on; 6.3 million pixels). Reference = Esri 2023 land cover.

| | U-Net (ours) | Baseline: Esri 2022 reused as 2023 |
| --- | --- | --- |
| Overall accuracy | **96.4%** | 95.6% |
| IoU built | **0.919** | 0.887 |
| IoU open land | **0.946** | 0.934 |
| IoU vegetation | 0.285 | 0.556 |

The model beats "nothing changed" on the classes that drive growth mapping (built, open land).
It is weak on vegetation, because Esri's vegetation class is rare and patchy in Riyadh, so the
greenery indicator uses NDVI instead of the model class.

**Independent reference check:** 55 of the 114 construction sites mapped by OpenStreetMap
volunteers (48%) are touched by a new-development or earthworks detection. Many of the rest are
small sites inside built-up blocks, below what 10 m pixels resolve.

**Radiometric consistency:** each year is scaled to a reference year (2023) using
pseudo-invariant pixels (built or open in every year); the gains stay within ±8%, and change
thresholds are computed per year pair (median + 5 MAD). Greenery still jumps in 2022; part of the
year-to-year swing reflects rainfall and irrigation, so read it as a trend, not as exact hectares.

![Swipe comparison 2019 vs 2026](docs/screenshot_compare.jpg)


## Pipeline

```
OSM boundaries ──► Sentinel-2 L2A (STAC) ──► annual cloud-free composites (10 m, 2019-2026)
                                                    │
Esri 10 m land cover 2019-2023 (weak labels) ──► U-Net land-cover model (GPU)
                                                    │
                          yearly land-cover maps ──► new development · earthworks · greenery
Overture buildings & roads, OSM construction ──────► per-district indicators ──► web viewer
```

| Step | Module | What it does |
| --- | --- | --- |
| 1 | `aoi.py` | City outline (14 sub-municipalities) and districts from OpenStreetMap |
| 2 | `s2.py` | Least-cloudy scene per month, SCL cloud mask, baseline-04.00 offset fix, per-pixel median |
| 3 | `labels.py` | Esri annual land cover resampled to the same 10 m grid, 4 classes |
| 4 | `model.py` | U-Net (ResNet-34, 10 input channels); spatial-block **and** temporal hold-out |
| 5 | `mapping.py` | Land-cover map for every year, city mask applied |
| 6 | `vectors.py` | Overture buildings and roads via DuckDB on S3; OSM construction sites |
| 7 | `change.py` | Greenery (NDVI), new development (temporal-consistency rule), earthworks (robust change) |
| 8 | `districts.py` | Indicators per district (CSV + GeoPackage) |
| 9 | `export_web.py` | Web-Mercator images and simplified GeoJSON for the viewer |

`highres/highres.py` is the companion module for sub-metre imagery (single buildings under
construction, construction sites, construction waste): multi-class U-Net, spatial-block split,
object-level scoring (IoU >= 0.5) and like-for-like comparison against any baseline layer.

Full explanation of every design choice: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Run it

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -r requirements.txt
$env:PYTHON = "python"; .\scripts\run_all.ps1
```

Every step skips outputs that already exist. A GPU is used for training if present.
Data volume: about 1 GB of composites per year are read from Planetary Computer.

## Honest limits

* **Labels are model output.** Esri land cover is itself predicted; the scores above measure
  agreement with it on years and places the model never saw, not field accuracy.
* **10 m pixels.** Individual buildings, small construction sites and construction waste are
  below what Sentinel-2 resolves. Those use cases need sub-metre imagery and the `highres`
  module.
* **Greenery.** Measured with an NDVI threshold on the annual median; irrigated lawns and
  palms register, sparse desert shrubs mostly do not.
* **Districts.** Only districts mapped as polygons in OpenStreetMap get a row.

## Data and licences

Contains modified Copernicus Sentinel data (2019-2026), accessed through Microsoft Planetary
Computer. Esri / Impact Observatory 10 m Annual Land Use Land Cover (CC BY 4.0). Overture Maps
Foundation data (buildings and transportation, ODbL and CDLA-Permissive). © OpenStreetMap
contributors (ODbL). Basemap © CARTO.

Built by Mohamed Gamal, GIS & GeoBIM Solutions Manager, with AI assistance for code.
