# GeoAI use cases on 8 cm aerial imagery (Washington, DC)

Test area: 640 x 640 m in American University Park. Pretrained Esri deep learning models in ArcGIS Pro 3.7, no fine-tuning, scored against the city's planimetric data (2023).

| Use case | Metric | Result |
|---|---|---|
| Building footprints | pixel F1 / object F1 (IoU >= 0.5) | 0.83 / 0.78 (precision 0.88, recall 0.70) |
| Road surfaces | pixel F1 / IoU | 0.74 / 0.59 |
| Green cover | NDVI + LiDAR height | low 23%, tall 47% (not validated) |
| Vehicles | count | 269 detections (not validated) |

## Buildings
![buildings](01_buildings.jpg)

## Roads
![roads](02_roads.jpg)

## Green cover
Buildings are masked with the official footprints before the NDVI step.

![green](03_green.jpg)

## Vehicles
![vehicles](04_cars.jpg)

## Known limits
- Building recall is 0.70; merging a second tile scale did not improve it.
- The road model leaves gaps under tree canopy.
- Vehicle detection has some false positives and misses.
- Model weights are not included.

## Own model
A building model trained for this task (ImageNet initialisation) is in [own-model](own-model/): object F1 0.81 against 0.77 for the Esri model on this area (same regularization for both, trained on the same city).

Data: District of Columbia (OCTO) orthophoto 2023, Planimetrics 2023 and LiDAR nDSM 2024, open data, CC BY 4.0. The figures and overlays were produced from these data.
