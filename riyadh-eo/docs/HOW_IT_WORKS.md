# How the Riyadh GeoAI pipeline works

A walk-through of every stage, the reason behind each design choice, and the questions an
interviewer is likely to ask about it.

## 1. Area of interest (`aoi.py`)

* **What:** Riyadh city = union of the 14 OSM sub-municipalities (admin level 9) inside Riyadh
  governorate; districts = OSM admin level 10.
* **How:** Overpass API returns each boundary relation as raw ways; the ways are stitched into
  rings (`linemerge` + `polygonize`, with a noding fallback for rings that touch).
* **Why not a bounding box:** statistics per district need real administrative units, and a box
  would mix in desert and neighbouring governorates.
* **Limit:** OSM has polygons for about 120 of Riyadh's districts; unmapped districts are
  covered by the city outline but get no district row.

## 2. Annual Sentinel-2 composites (`s2.py`)

* **Data:** Sentinel-2 L2A (surface reflectance) from Microsoft Planetary Computer through its
  STAC API; only the pixels inside the AOI are read from cloud-optimised GeoTIFFs (no full
  scene downloads).
* **Scene choice:** the least-cloudy date of each month (12 dates/year), so every season is
  represented equally and one hazy month cannot dominate.
* **Cloud mask:** the scene classification layer (SCL) removes no-data, saturated, cloud
  shadow, medium/high cloud and cirrus pixels.
* **Harmonisation:** from processing baseline 04.00 (January 2022) ESA adds +1000 to every
  reflectance value. Without subtracting it, every pixel looks brighter after 2022 and a change
  detector would report the whole city as "changed". This is a classic Sentinel-2 pitfall.
* **Composite:** per-pixel median over the valid dates. The median ignores leftover cloud
  edges and dust better than the mean.
* **Output:** 6 bands (blue, green, red, NIR, SWIR1, SWIR2) at 10 m in UTM 38N, plus a count of
  valid observations per pixel (a quality layer).

## 3. Weak labels (`labels.py`)

* Esri / Impact Observatory annual land cover (10 m, 2017-2023) is resampled onto the exact
  composite grid and remapped to four classes: open land, built, vegetation, water.
* **Why "weak":** these labels are themselves model output. They are good enough to teach a
  model, but scores against them measure *agreement with Esri*, not ground truth.

## 4. Land-cover U-Net (`model.py`, `mapping.py`)

* **Input:** 10 channels = 6 bands + NDVI, NDBI, MNDWI, BSI.
* **Model:** U-Net with a ResNet-34 encoder (ImageNet weights, first layer adapted to 10
  channels), trained with weighted cross-entropy and mixed precision on the RTX 4070.
* **No leakage, in space and time:** the city is cut into 2.56 km blocks split into 5 folds;
  fold 0 is never trained on. Training uses 2019-2021, model selection uses 2022, the final
  test is 2023 on the held-out blocks.
* **Baseline:** "persistence" - Esri's 2022 map used as the 2023 answer. A model has to beat
  "nothing changed" to be useful for change detection.
* **Why train our own model at all:** Esri stops at 2023. One model applied to every year
  (2019-2026) gives maps that are consistent from year to year, which change analysis needs.

## 5. Use cases (`change.py`, `districts.py`)

| Use case | Method | Output |
| --- | --- | --- |
| Greenery | vegetation class area and mean NDVI per year | city and district trend |
| New urban development | open land in 2019-2020 that became built and **stayed** built to the latest year; the first such year is recorded | polygons with `first_year` |
| Earthworks / construction activity | year-to-year spectral change magnitude on non-vegetated land, threshold = median + 5 x MAD (robust to the many unchanged pixels) | polygons with `year` |
| Buildings | Overture Maps footprints (DuckDB reads only the AOI's row groups from S3) | count, footprint cover per district |
| Roads | Overture transportation segments | km and km/km² per district |

* **Temporal consistency rule:** a pixel only counts as new development if it stays built in
  every later year. A single noisy year cannot create a false "new building".
* **Minimum mapping unit:** 0.5 ha (50 pixels), because isolated 10 m pixels are mostly noise.
* **Reference check:** OSM `landuse=construction` polygons, mapped independently by volunteers.

## 6. Web viewer (`export_web.py`, `web/`)

* Rasters are warped to Web Mercator and saved as JPEG/PNG so MapLibre can show them as plain
  image overlays (no tile server needed); vectors are simplified GeoJSON.
* Year slider, swipe comparison between any two years, per-district choropleths, district
  cards and a city trend chart. Fully static, so it can be hosted on any CDN.

## 7. High-resolution module (`highres/highres.py`)

Sub-metre imagery is needed for single buildings under construction and for construction
waste. This script trains a multi-class U-Net on one scene and its polygon labels, then scores
predictions **object by object** (one-to-one matching at IoU >= 0.5) and **by area**, on held-out
spatial blocks. Any baseline layer (for example another system's detections) can be scored on
the same blocks, so the comparison is fair.

## Questions to be ready for

1. *Why a median composite?* Robust to residual cloud, shadow and dust; one value per year.
2. *What is the +1000 offset?* Processing baseline 04.00; subtract it or 2022+ looks brighter.
3. *How did you avoid data leakage?* Spatial blocks + separate years for train/val/test.
4. *Your labels come from another model - is that a problem?* Yes for evaluation (we report
   agreement, not accuracy); acceptable for training; the persistence baseline shows the model
   learns more than copying.
5. *Why U-Net?* Encoder-decoder with skip connections keeps 10 m detail while using context.
6. *What does 10 m not see?* Single buildings, small sites, construction waste - hence the
   high-resolution module.
7. *How would you put this into production?* Schedule the composite per quarter, store COGs,
   run inference on new periods only, publish layers as tiles (PMTiles) and keep a labelled
   validation set from field or VHR checks.
