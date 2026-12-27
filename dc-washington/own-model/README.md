# BUNYAN: own building footprint model

U-Net with an EfficientNet-B5 encoder (ImageNet initialisation), two outputs (building, edge).
Trained on 1,158 tiles (1024 px at 0.15 m) of the 2023 DC orthophoto, labelled with DC Planimetrics footprints; 105 validation tiles. 60 epochs on an RTX 4070 Laptop GPU.

## Result on a held-out area (American University Park, 990 reference buildings)
Both sets of polygons were regularized with ArcGIS Regularize Building Footprint using the same settings.

| Metric | Esri pretrained (USA) | Own model |
|---|---|---|
| Object F1, IoU >= 0.5 | 0.771 | 0.809 |
| Object F1, IoU >= 0.75 | 0.449 | 0.621 |
| Pixel F1 | 0.822 | 0.873 |

![comparison](comparison.jpg)

Left to right: reference, Esri pretrained, own model.

## What this does and does not show
- The own model is trained on the same city, imagery and label source as the test area. The Esri model is a general model used without fine-tuning. This is not evidence that the own model is better elsewhere.
- One residential test area only. No training tile overlaps it; the nearest is 24 m away.
- See the unseen-city test below.

## Unseen city: Christchurch, New Zealand
The model was not trained or tuned on this city (threshold fixed at 0.6 from DC validation). Area: 1.2 x 1.44 km in the city centre, LINZ 2020-2021 orthophoto resampled to 0.15 m, scored against 948 LINZ building outlines captured from the same survey. Same regularization for both models.

| Metric | Esri pretrained (USA) | Own model |
|---|---|---|
| Object F1, IoU >= 0.5 | 0.580 | 0.661 |
| Object precision / recall, IoU >= 0.5 | 0.50 / 0.70 | 0.70 / 0.63 |
| Object F1, IoU >= 0.75 | 0.342 | 0.415 |
| Pixel F1 | 0.796 | 0.864 |

![christchurch](christchurch.jpg)

Two fixed 180 m windows (not chosen by score). Weak points of the own model: it leaves large holes in very large roofs, it includes parts of construction sites, and it finds fewer of the buildings than the Esri model (lower recall). One city and one area only.

Imagery and building outlines: Toitu Te Whenua Land Information New Zealand, CC BY 4.0.

## Version 2: more varied training data
Added 477 training and 48 validation tiles from the Netherlands (PDOK aerial imagery, CC BY 4.0; BAG building footprints, CC0), chosen around ports, industry, logistics, city centres and suburbs. Tiles with a roof above 2,000 m2 are sampled 2.5 times more often and random downscaling gives the network more context. Fine-tuned from version 1 for 30 epochs at threshold 0.6.

| Unseen city (Christchurch) | Esri pretrained | Version 1 | Version 2 |
|---|---|---|---|
| Object F1, IoU >= 0.5 | 0.580 | 0.661 | 0.698 |
| Object precision / recall | 0.50 / 0.70 | 0.70 / 0.63 | 0.73 / 0.67 |
| Object F1, IoU >= 0.75 | 0.342 | 0.415 | 0.445 |
| Pixel F1 | 0.796 | 0.864 | 0.876 |

| DC test area (American University Park) | Esri pretrained | Version 1 | Version 2 |
|---|---|---|---|
| Object F1, IoU >= 0.5 | 0.771 | 0.809 | 0.813 |
| Object F1, IoU >= 0.75 | 0.449 | 0.621 | 0.593 |
| Pixel F1 | 0.822 | 0.873 | 0.865 |

![version 2](compare_v2.jpg)

Read with care:
- On its home area version 2 is slightly less precise than version 1 at strict overlap (F1 at 0.75 and pixel F1 went down).
- The weaknesses to fix were identified by looking at Christchurch results, so that test is no longer fully blind for version 2. No Christchurch or New Zealand data was used in training.
- Very large roofs are still not solved: the biggest roof in the example is still broken apart.

## BUNYAN (version 3)
BUNYAN ("structure" in Arabic) is the name of this model from version 3. It adds 504 training and 58 validation tiles from France (IGN BD ORTHO imagery and BD TOPO buildings, Licence Ouverte 2.0), uses 2,144 training tiles in total, stronger colour, blur and scale augmentation, and keeps an exponential moving average of the weights. 36 epochs, fine-tuned from version 2. Inference settings were chosen on validation tiles only (single scale, threshold 0.6; multi-scale merging did not help).

### Blind test: Wellington, New Zealand (Newtown)
1.2 x 1.44 km, 2021 orthophoto at 0.15 m, 2,359 LINZ building outlines captured from the same survey. The city was not used for training or for any choice, and no model was run on it until training had finished. Same regularization for all.

| Metric | Esri pretrained (USA) | Version 1 | Version 2 | BUNYAN |
|---|---|---|---|---|
| Pixel F1 | 0.851 | 0.633 | 0.577 | 0.905 |
| Object F1, IoU >= 0.5 | 0.808 | 0.391 | 0.355 | 0.781 |
| Object precision / recall | 0.81 / 0.81 | 0.64 / 0.28 | 0.63 / 0.25 | 0.84 / 0.73 |
| Object F1, IoU >= 0.75 | 0.642 | 0.236 | 0.202 | 0.643 |

![BUNYAN on Wellington](bunyan_wellington.jpg)

Two fixed windows (not chosen by score): reference, Esri, version 2, BUNYAN.

### Earlier test areas with BUNYAN
| Metric | Christchurch: Esri / v2 / BUNYAN | DC: Esri / v2 / BUNYAN |
|---|---|---|
| Object F1, IoU >= 0.5 | 0.580 / 0.698 / 0.711 | 0.771 / 0.813 / 0.814 |
| Object F1, IoU >= 0.75 | 0.342 / 0.445 / 0.478 | 0.449 / 0.593 / 0.585 |
| Pixel F1 | 0.796 / 0.876 / 0.877 | 0.822 / 0.865 / 0.867 |

What this shows and does not show:
- On the blind city BUNYAN covers building area better than the Esri model (pixel F1) and is level at strict overlap, but the Esri model still finds more individual buildings (object F1 at 0.5, recall 0.81 against 0.73).
- Versions 1 and 2 failed on Wellington, missing many pale roofs. The earlier tests had not revealed this.
- The Esri model is used here as published, without fine-tuning. Three test areas in two countries are not a general benchmark.

## Two more locked blind cities: Hamilton and Dunedin, New Zealand
Cities, weights (SHA-256), and inference settings were written to `blind2_lock.json` before any imagery or reference was fetched. Instance separation was first tuned on validation tiles only (edge threshold 0.1). Each area is 1.2 x 1.44 km, scored against LINZ outlines captured from the same survey (Hamilton 2020-2021, Dunedin 2018-2019), resampled to 0.15 m. Same regularization for both models.

| Metric | Hamilton: Esri / BUNYAN | Dunedin: Esri / BUNYAN |
|---|---|---|
| Pixel F1 | 0.856 / 0.919 | 0.881 / 0.940 |
| Object F1, IoU >= 0.5 | 0.820 / 0.872 | 0.795 / 0.809 |
| Object precision, IoU >= 0.5 | 0.747 / 0.838 | 0.800 / 0.860 |
| Object recall, IoU >= 0.5 | 0.910 / 0.908 | 0.791 / 0.765 |
| Object F1, IoU >= 0.75 | 0.695 / 0.762 | 0.628 / 0.708 |

![Dunedin](blind2_dunedin.jpg)

![Hamilton](blind2_hamilton.jpg)

Read with care:
- In Dunedin the Esri model still finds more individual buildings (higher recall).
- The previous edge threshold (0.5), recorded as the secondary setting, scored higher than the new one in Hamilton (object F1 0.899) and lower in Dunedin (0.792).
- The Esri model is a general USA model, used as published without fine-tuning, outside its home country. Both cities are in New Zealand. This is not a general benchmark.

## BUNYAN Land (first version): 8-class land cover
Trained on IGN FLAIR 0.2 m imagery (Licence Ouverte 2.0). Held-out test on two French departments not used for any choice (2,500 patches): mean IoU 0.584, overall accuracy 0.780.

| Water | Building | Trees | Paved | Farmland | Grass | Bare land | Greenhouse |
|---|---|---|---|---|---|---|---|
| 0.82 | 0.77 | 0.70 | 0.67 | 0.62 | 0.54 | 0.53 | 0.04 |

Greenhouse detection is not usable yet. The model has not been tested in desert cities and has not been compared with another land cover model.

## Vehicles (Esri Car_USA, not validated)
4,071 detections across four 640 x 640 m areas, after removing detections on water.

![vehicles](vehicles.jpg)

Data: District of Columbia (OCTO) orthophoto, Planimetrics and waterbodies, 2023, CC BY 4.0. Model weights are not included.
