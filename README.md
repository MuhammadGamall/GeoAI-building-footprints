# Building Footprint Segmentation from Aerial Imagery (U-Net)

This project trains a U-Net with a ResNet34 encoder to extract building footprints from 0.3 m aerial imagery, and exports the results as GeoTIFF and GeoPackage layers.

## Results

Pixel-level metrics for the building class on the held-out WHU test split (2,416 tiles, threshold 0.5):

| IoU | F1 | Precision | Recall |
|---|---|---|---|
| 0.884 | 0.938 | 0.936 | 0.941 |

The best validation IoU was 0.912 (1,036 tiles). The checkpoint was selected on validation data only.

## Method

- Data: 4,736 training tiles of 512 x 512 pixels
- Encoder: ResNet34 pretrained on ImageNet
- Loss: binary cross-entropy plus Dice
- Optimiser: AdamW with a one-cycle schedule, 30 epochs, batch size 16, mixed precision
- Hardware: NVIDIA RTX 4070 Laptop GPU (8 GB), about 1.8 minutes per epoch after the first

## Usage

```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python train.py --batch 16
python evaluate.py
python predict.py path\to\image.tif
```

Paths are set in `common.py` (default root: `D:\geoai`). `predict.py` expects an 8-bit RGB image at a resolution close to 0.3 m.

## Data

The data are not included in this repository. Download the cropped aerial tiles from the [WHU Building Dataset page](https://gpcv.whu.edu.cn/data/building_dataset.html). The page states no licence, so please check the terms before any reuse.

## Limitations

The model was trained and tested on imagery from a single city (Christchurch, New Zealand). Its accuracy elsewhere has not been measured and is likely to be lower.

## Citation

S. Ji, S. Wei and M. Lu, "Fully Convolutional Networks for Multisource Building Extraction From an Open Aerial and Satellite Imagery Data Set", IEEE Transactions on Geoscience and Remote Sensing, 2018. https://doi.org/10.1109/TGRS.2018.2858817
