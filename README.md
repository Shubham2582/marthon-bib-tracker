# Marathon bib detection

Finds runners' bib numbers in marathon photos and video, so event photos can be matched to the right runner.

A version of this system was used at three district-level marathons in Chhattisgarh: Abujh Maad (2025 and 2026) and Jagdalpur (2026).

<p align="center">
  <img src="weights/bib_detection/val_batch1_pred.jpg" alt="Bib regions detected on validation images" width="85%">
</p>

## How it works

Two YOLO11s models run one after the other:

1. **Bib detector** (640×640) finds the bib region on each runner. Trained on the RBNR dataset with heavy augmentation.
2. **Digit detector** (320×320) reads the digits inside each bib crop. Trained on a subset of SVHN.

Digits are ordered left to right into a bib number. For video, a ByteTrack-style tracker (with a simple IoU centroid tracker as fallback) keeps one number per runner across frames.

## Results

Validation results from training:

| | Bib detection | Digit recognition |
|---|---|---|
| mAP@0.5 | 90.7% | 86.7% |
| mAP@0.5:0.95 | 63.4% | 39.5% |
| Precision | 83.2% | 88.5% |
| Recall | 83.2% | 82.1% |

Both stages together take about 5 ms per image on GPU. Training curves, confusion matrices and sample predictions are in `weights/bib_detection/` and `weights/digit_detection/`.

## Run it

```bash
git clone https://github.com/Shubham2582/marthon-bib-tracker.git
cd marthon-bib-tracker
pip install -r requirements.txt

# image, folder or video
python test_marathon_bib.py path/to/input \
    --bib_model path/to/bib_detector.pt \
    --digit_model path/to/digit_detector.pt \
    --output ./results
```

Trained weights are not included in this repo. To train your own:

```bash
python data/prepare_rbnr.py --rbnr_dir path/to/RBNR --augment   # bib dataset
python data/prepare_svhn.py --svhn_dir path/to/SVHN --augment   # digit dataset
python train/train_bib_detector.py --data path/to/bib_data.yaml
python train/train_digit_detector.py --data path/to/digit_data.yaml
```

Settings live in `config/default.yaml`. ONNX Runtime and TensorRT export helpers are in `inference/`.

## Layout

```
config/      YAML settings
data/        dataset preparation and augmentation
models/      bib, digit and two-stage detectors
train/       training scripts
inference/   inference and export helpers
utils/       tracking and visualisation
weights/     training plots and sample predictions
```

## Credits

[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [ByteTrack](https://github.com/ifzhang/ByteTrack), and the RBNR and SVHN dataset authors.
