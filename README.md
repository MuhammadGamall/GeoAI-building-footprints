# Building Footprint Segmentation from Aerial Imagery (U-Net)

This project trains a U-Net to extract building footprints from 0.3 m aerial imagery, and exports the results as GeoTIFF and GeoPackage layers. It compares a ResNet34 baseline with an EfficientNet-B4 model trained with stronger augmentation.

## Results

Pixel-level metrics for the building class on the held-out WHU test split (2,416 tiles, threshold 0.5):

| Model | IoU | F1 | Precision | Recall |
|---|---|---|---|---|
| ResNet34 (baseline) | 0.884 | 0.938 | 0.936 | 0.941 |
| ResNet34 + TTA | 0.890 | 0.942 | 0.941 | 0.943 |
| EfficientNet-B4 | 0.899 | 0.947 | 0.949 | 0.945 |
| EfficientNet-B4 + TTA | 0.903 | 0.949 | 0.954 | 0.944 |

TTA (test-time augmentation) averages the predictions over 8 flips and rotations of each tile. Checkpoints and thresholds were selected on validation data only (1,036 tiles). The encoder and the augmentation were changed together, so their separate effects were not measured.

## Method

- Data: 4,736 training tiles of 512 x 512 pixels
- Encoders: ResNet34 and EfficientNet-B4, pretrained on ImageNet
- Loss: binary cross-entropy plus Dice
- Optimiser: AdamW with a one-cycle schedule and mixed precision
- Baseline: 30 epochs
- EfficientNet-B4: 40 epochs, batch size 8, with added scaling, rotation, gamma, blur and noise augmentation
- Hardware: NVIDIA RTX 4070 Laptop GPU (8 GB)

## Usage

```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Baseline:

```
python train.py --batch 16
python evaluate.py
python improve.py
```

EfficientNet-B4 (PowerShell):

```
$env:GEOAI_RUN="runs_b4"; $env:GEOAI_ENCODER="efficientnet-b4"; $env:GEOAI_AUG="strong"
python train.py --epochs 40 --batch 8
python evaluate.py
python improve.py
python predict.py path\to\image.tif
```

`predict.py` uses the model selected by these variables, without TTA. It expects an 8-bit RGB image at a resolution close to 0.3 m. Paths are set in `common.py` (default root: `D:\geoai`).

## Comparing outputs against a reference

`compare.py` scores building polygons from one or more models against hand-drawn reference polygons, inside an area of interest where the reference is complete. It reports area IoU and F1, building-level precision, recall and F1 (one-to-one matching at IoU 0.5 or above), and saves the missed and false buildings as GeoPackage layers.

```
python compare.py --reference ref.gpkg --aoi aoi.gpkg --pred model_a=a.gpkg --pred model_b=b.gpkg --out report
```

## Data

The data are not included in this repository. Download the cropped aerial tiles from the [WHU Building Dataset page](https://gpcv.whu.edu.cn/data/building_dataset.html). The page states no licence, so please check the terms before any reuse.

## Limitations

The models were trained and tested on imagery from a single city (Christchurch, New Zealand). Their accuracy elsewhere has not been measured and is likely to be lower.

## Citation

S. Ji, S. Wei and M. Lu, "Fully Convolutional Networks for Multisource Building Extraction From an Open Aerial and Satellite Imagery Data Set", IEEE Transactions on Geoscience and Remote Sensing, 2018. https://doi.org/10.1109/TGRS.2018.2858817
