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
- A test on a city the model has never seen is the next step.

## Vehicles (Esri Car_USA, not validated)
4,071 detections across four 640 x 640 m areas, after removing detections on water.

![vehicles](vehicles.jpg)

Data: District of Columbia (OCTO) orthophoto, Planimetrics and waterbodies, 2023, CC BY 4.0. Model weights are not included.
