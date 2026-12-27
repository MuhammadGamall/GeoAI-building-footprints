# Own building footprint model (Washington, DC)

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

## Vehicles (Esri Car_USA, not validated)
4,071 detections across four 640 x 640 m areas, after removing detections on water.

![vehicles](vehicles.jpg)

Data: District of Columbia (OCTO) orthophoto, Planimetrics and waterbodies, 2023, CC BY 4.0. Model weights are not included.
