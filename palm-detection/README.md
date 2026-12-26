# Date palm detection from drone imagery

This experiment applies the pretrained **Palm Tree Detection** model from ArcGIS Living Atlas to a drone orthomosaic (about 3.5 cm) of an orchard area in Sindh, Pakistan.

![Overview](overview.jpg)
![Close-up](closeup.jpg)

## Method
1. `detect.py` runs the model in ArcGIS Pro at four cell sizes (7, 10, 15 and 20 cm).
2. `merge.py` removes weak (confidence below 30) and very small (under 3 m) boxes, then merges overlapping detections.

## Result
1,036 palms were detected. A visual check of three sample areas suggests that almost all boxes are correct, while recall is roughly 90% in open orchard and nearer 75% in dense canopy. These are visual estimates rather than a measured accuracy, since no ground truth is available. The filters were tuned on one of the sample areas, and blurred mosaic edges are largely missed, so the count is not a full inventory.

## Data and model
Imagery: OpenAerialMap contributors, CC BY 4.0 (changes made: detection boxes drawn, resampled). The model weights are not included in this repository.
