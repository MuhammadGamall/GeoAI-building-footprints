# Building extraction on Maxar very high resolution imagery

Buildings are extracted from Maxar Open Data satellite scenes (0.31 to 0.37 m source, resampled to 0.3 m) with a U-Net
(EfficientNet-B4) trained on the WHU aerial dataset, fine-tuned on other parts of the same scenes, then turned into
polygons with squared corners.

![St. Petersburg](images/stpete_0_cover.jpg)

## Results

Average of four 460 x 460 m test areas per city, excluded from fine-tuning:

| City | IoU (raw mask) | IoU (polygons) | F1 | Precision | Recall |
|---|---|---|---|---|---|
| St. Petersburg, Florida | 0.647 | 0.638 | 0.779 | 0.774 | 0.785 |
| Marrakech, Morocco | 0.404 | 0.402 | 0.566 | 0.592 | 0.615 |

## Limitations

- The reference is OpenStreetMap and Microsoft building footprints from Overture Maps, not a manual survey.
  It can be incomplete or shifted against the imagery, and fine-tuning used the same kind of labels.
- Attached buildings are often extracted as one polygon, so the output is not a building count.
- Marrakech scores are low: the dense attached fabric is not solved by this model.
- Squaring the corners makes cleaner vectors but does not improve pixel IoU.

## Steps

`find.py` (search the catalogue), `run.py` (baseline), `finetune.py`, `refine.py` (polygons), `render2.py` (figures).
Model code and weights location follow the main project; weights are not included.

## Data and licence

Imagery: Maxar Open Data Program, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial use
with attribution. The images here are modified (cropped, resampled, annotated).
Reference: (c) OpenStreetMap contributors and Microsoft, via [Overture Maps](https://overturemaps.org) (ODbL).

## Comparison with a pretrained footprint model

The fine-tuned U-Net was compared with the pretrained Building Footprint Extraction models from ArcGIS Living Atlas (USA model for St Petersburg, Africa model for Marrakech, threshold 0.5) on the same four test windows per city, using Overture footprints as the reference.

| City | Model | Pixel IoU | Pixel F1 | Building-level F1 (IoU >= 0.5) |
|---|---|---|---|---|
| St Petersburg | U-Net (fine-tuned) | 0.631 | 0.774 | 0.543 |
| St Petersburg | Pretrained | 0.558 | 0.717 | 0.713 |
| Marrakech | U-Net (fine-tuned) | 0.407 | 0.578 | 0.092 |
| Marrakech | Pretrained | 0.285 | 0.444 | 0.074 |

The U-Net covers building area better, whereas the pretrained model separates individual buildings much better in St Petersburg. Neither is adequate for individual footprints in dense Marrakech. The comparison is not fully neutral: the U-Net was fine-tuned on other parts of the same scenes, and the 0.5 threshold was chosen after seeing that the default of 0.9 performed much worse (building-level F1 0.399 in St Petersburg).
