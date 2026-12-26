# AI-Based Fire and Smoke Detection System

A deep learning system that detects **fire** and **smoke** in images. It draws a bounding box around each detection and reports the class and the confidence score. The project covers the full pipeline: dataset analysis, data preparation, model training, model improvement, evaluation, inference code and a Streamlit web interface.

**Model:** YOLOv8 (Ultralytics) | **Dataset:** D-Fire | **Interface:** Streamlit

## Demo

- **Demo video:** TODO (paste the video link here)
- **Screenshot of the application:**

![Application screenshot](docs/app_screenshot.png)

## Quick start

```bash
git clone https://github.com/fire-smoke-team/fire-smoke-detection.git
cd fire-smoke-detection
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py
```

The final model (`models/best.pt`) is included in the repository, so the detection page works without downloading anything. Example images for testing can be taken from the D-Fire test set (see [Dataset](#dataset-d-fire)).

## Results at a glance

Both models were evaluated on the clean test set (4,306 images, 5,189 objects).

| Model | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| YOLOv8n (baseline) | 75.65% | 69.08% | 75.29% | 43.18% |
| **YOLOv8s (selected)** | 75.91% | 71.39% | 76.46% | 43.78% |

YOLOv8s was selected as the final model because its higher recall means fewer missed detections, which is critical in fire alarm systems, at the cost of more false alarms (see [Evaluation](#evaluation)). Fire is harder to detect than smoke for both models.

## Team

| # | Name | Responsibility | Main files |
| # | Name | Responsibility | Main files |
|---|---|---|---|
| 1 | Aisha Ahmed Saad | Data analysis and quality checking | `scripts/dataset_analysis.py`, `scripts/dataset_validation.py`, `scripts/create_subset.py` |
| 2 | Yara Ibrahim Bikhatro | Data preprocessing and augmentation | `scripts/preprocessing.py`, `scripts/augmentation.py`, `data/data.yaml` |
| 3 | Eman Abdullah Mohamed | Baseline model training | `scripts/train_model.py` |
| 4 | Sohaila Reda Mofreh | Model improvement and experiments | `scripts/model_optimization.py` |
| 5 | Rahma Gaber Abbas | Model evaluation and testing | `scripts/model_evaluation.py`, `scripts/robustness_testing.py`, `scripts/error_analysis.py` |
| 6 | Bassant Mohamed Adel | Inference and detection | `app/inference.py`, `app/detection_utils.py` |
| 7 | Amira Mahmoud El-Sayed | User interface and integration | `app/app.py` |

Team conventions (paths, file names, function contracts and Git rules) are in `CONTRACTS.md`.

## Project structure

```text
fire-smoke-detection/
├── app/
│   ├── app.py                 Streamlit interface
│   ├── inference.py           load_model() and predict()
│   └── detection_utils.py     helpers for detections
├── data/
│   ├── data.yaml              dataset configuration (clean + augmented train data)
│   ├── data_colab.yaml        copy of data.yaml used by the baseline training run
│   └── data_subset.yaml       25% subset for quick experiments
├── models/
│   ├── best.pt                final model (copy of exp_yolov8s_best.pt)
│   ├── baseline_best.pt       YOLOv8n weights
│   └── exp_yolov8s_best.pt    YOLOv8s weights
├── docs/
│   └── app_screenshot.png     screenshot used in this README
├── report/
│   ├── task1_dataset_analysis.md
│   ├── task4_model_improvement.md
│   ├── task5_model_evaluation.md
│   └── figures/               plots, curves, CSV files
├── scripts/                   analysis, preparation, training, evaluation
├── args.yaml                  training arguments of the baseline run
├── packages.txt               system packages installed by the dev container (libgl1, libglib2.0-0)
├── requirements.txt
└── CONTRACTS.md
```

The `datasets/` folder is created locally and is **not** stored on GitHub (it is listed in `.gitignore`).

## Installation

Requirements: Python 3.11 (the version configured in the dev container), pip and Git.
Requirements: Python 3.11 (the version configured in the dev container), pip and Git.

```bash
git clone https://github.com/fire-smoke-team/fire-smoke-detection.git
git clone https://github.com/fire-smoke-team/fire-smoke-detection.git
cd fire-smoke-detection
python -m venv venv
```

Activate the environment:
Activate the environment:

```bash
# Windows
# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

# Linux / macOS
source venv/bin/activate
```

Install the dependencies:
Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`(venv)` must appear at the beginning of the terminal line. Run every command in this document **from the project root**, because the paths are relative.
`(venv)` must appear at the beginning of the terminal line. Run every command in this document **from the project root**, because the paths are relative.

## Dataset (D-Fire)

D-Fire contains **21,527 images** with YOLO-format labels for two classes: `0 = smoke` and `1 = fire`. Use the version that is already split into train, validation and test sets.

| Split | Images |
|---|---:|
| train | 14,122 |
| val | 3,099 |
| test | 4,306 |

1. Download the dataset from the [official D-Fire page](https://github.com/gaiasd/DFireDataset) or from the [project Google Drive folder](https://drive.google.com/drive/folders/1FAVbemyxHqHJCo8Fuaz2kE_DRz8JiCLp?usp=sharing).
2. Extract it so that the structure is exactly:
D-Fire contains **21,527 images** with YOLO-format labels for two classes: `0 = smoke` and `1 = fire`. Use the version that is already split into train, validation and test sets.

| Split | Images |
|---|---:|
| train | 14,122 |
| val | 3,099 |
| test | 4,306 |

1. Download the dataset from the [official D-Fire page](https://github.com/gaiasd/DFireDataset) or from the [project Google Drive folder](https://drive.google.com/drive/folders/1FAVbemyxHqHJCo8Fuaz2kE_DRz8JiCLp?usp=sharing).
2. Extract it so that the structure is exactly:

```text
datasets/
└── data/
    ├── train/{images,labels}
    ├── val/{images,labels}
    └── test/{images,labels}
```

3. Check that the files are complete. Both numbers must be **21527** (PowerShell):
└── data/
    ├── train/{images,labels}
    ├── val/{images,labels}
    └── test/{images,labels}
```

3. Check that the files are complete. Both numbers must be **21527** (PowerShell):

```powershell
(Get-ChildItem datasets/data -Recurse -Include *.jpg,*.jpeg,*.png).Count
(Get-ChildItem datasets/data -Recurse -Include *.txt).Count
(Get-ChildItem datasets/data -Recurse -Include *.jpg,*.jpeg,*.png).Count
(Get-ChildItem datasets/data -Recurse -Include *.txt).Count
```

### What the analysis found (Task 1)

The full analysis is in `report/task1_dataset_analysis.md`. The main points:

- 45.7% of the images contain neither fire nor smoke (empty label files). They are valid negative examples and are kept in training.
- At box level the classes are balanced (14,692 fire and 11,865 smoke boxes), but **fire-only images are about 5 times rarer than smoke-only images**.
- Fire boxes are very small: the median fire box covers about 0.5% of the image, and 64% of them cover less than 1%.
- There are no corrupted images and no exact duplicate images. 347 label lines in 294 files have problems: 321 boxes slightly cross the image border and 26 lines have invalid coordinates.

## Data preparation

Run these two steps once, in this order. The original data is never modified.

### 1. Clean copy: `scripts/preprocessing.py`

```bash
python scripts/preprocessing.py
```

Reads `datasets/data` and writes `datasets/clean` (about 3 GB, 3 to 5 minutes). It:

- clips boxes that cross the image border back into the image (379 boxes);
- drops label lines that are malformed, have an unknown class, or describe an empty box (18 boxes of size zero);
- writes every change to `report/figures/preprocessing_changes.csv`;
- checks that every split has the same number of images and labels.

If `data/excluded_images.txt` exists (one image name per line), those images are skipped. No such file is needed for D-Fire, because no corrupted or duplicate image was found.

### 2. Augmented training images: `scripts/augmentation.py`

```bash
python scripts/augmentation.py
```

Reads `datasets/clean/train` and writes `datasets/augmented/train` (one extra copy for each training image that contains fire, 3,828 images, about 1 minute).

- **Transforms:** horizontal flip, brightness and contrast change, light blur. There is no crop, zoom or rotation, so the small fire boxes are never cut. Bounding boxes are transformed together with the image.
- **Why only fire images:** fire is the weak class (see the analysis above).
- **Train only:** the validation and test sets are never augmented.
### What the analysis found (Task 1)

The full analysis is in `report/task1_dataset_analysis.md`. The main points:

- 45.7% of the images contain neither fire nor smoke (empty label files). They are valid negative examples and are kept in training.
- At box level the classes are balanced (14,692 fire and 11,865 smoke boxes), but **fire-only images are about 5 times rarer than smoke-only images**.
- Fire boxes are very small: the median fire box covers about 0.5% of the image, and 64% of them cover less than 1%.
- There are no corrupted images and no exact duplicate images. 347 label lines in 294 files have problems: 321 boxes slightly cross the image border and 26 lines have invalid coordinates.

## Data preparation

Run these two steps once, in this order. The original data is never modified.

### 1. Clean copy: `scripts/preprocessing.py`

```bash
python scripts/preprocessing.py
```

Reads `datasets/data` and writes `datasets/clean` (about 3 GB, 3 to 5 minutes). It:

- clips boxes that cross the image border back into the image (379 boxes);
- drops label lines that are malformed, have an unknown class, or describe an empty box (18 boxes of size zero);
- writes every change to `report/figures/preprocessing_changes.csv`;
- checks that every split has the same number of images and labels.

If `data/excluded_images.txt` exists (one image name per line), those images are skipped. No such file is needed for D-Fire, because no corrupted or duplicate image was found.

### 2. Augmented training images: `scripts/augmentation.py`

```bash
python scripts/augmentation.py
```

Reads `datasets/clean/train` and writes `datasets/augmented/train` (one extra copy for each training image that contains fire, 3,828 images, about 1 minute).

- **Transforms:** horizontal flip, brightness and contrast change, light blur. There is no crop, zoom or rotation, so the small fire boxes are never cut. Bounding boxes are transformed together with the image.
- **Why only fire images:** fire is the weak class (see the analysis above).
- **Train only:** the validation and test sets are never augmented.

### Dataset configuration: `data/data.yaml`

```yaml
path: datasets

train:
  - clean/train/images
  - augmented/train/images

val: clean/val/images
test: clean/test/images

nc: 2
names:
  0: smoke
  1: fire
```

The training set is therefore 14,122 clean images plus 3,828 augmented images (17,950 in total). `preprocessing.py` and `augmentation.py` read the class ids and names from this file.

### Optional: 25% subset for quick experiments

```bash
python scripts/create_subset.py
```

Creates `datasets/subset` (stratified, seed 42, 25% of train and val) and `data/data_subset.yaml`. The test set in that file is the original test set (`datasets/data/test`).

## Training

### Baseline: YOLOv8n
### Dataset configuration: `data/data.yaml`

```yaml
path: datasets

train:
  - clean/train/images
  - augmented/train/images

val: clean/val/images
test: clean/test/images

nc: 2
names:
  0: smoke
  1: fire
```

The training set is therefore 14,122 clean images plus 3,828 augmented images (17,950 in total). `preprocessing.py` and `augmentation.py` read the class ids and names from this file.

### Optional: 25% subset for quick experiments

```bash
python scripts/create_subset.py
```

Creates `datasets/subset` (stratified, seed 42, 25% of train and val) and `data/data_subset.yaml`. The test set in that file is the original test set (`datasets/data/test`).

## Training

### Baseline: YOLOv8n

| Parameter | Value |
|---|---|
| Model | YOLOv8n (pretrained, `yolov8n.pt`) |
| Model | YOLOv8n (pretrained, `yolov8n.pt`) |
| Epochs | 50 |
| Batch size | 8 |
| Image size | 640 |
| Batch size | 8 |
| Image size | 640 |
| Patience | 15 |
| Workers | 2 |
| Save period | 5 |

```bash
python scripts/train_model.py --train
```
| Save period | 5 |

```bash
python scripts/train_model.py --train
```

Training started on Google Colab and was continued on Kaggle from a saved checkpoint until it reached 50 epochs. Weights: `models/baseline_best.pt`. Training arguments: `args.yaml`. Training metrics: `report/figures/results.csv`.

### Experiment: YOLOv8s

Same data and settings as the baseline, with one change: the model size (YOLOv8n to YOLOv8s).

```bash
python scripts/model_optimization.py --train
python scripts/model_optimization.py --resume path/to/last.pt    # resume an interrupted run
```

Training ran on Colab (Tesla T4). The Colab session disconnected around epoch 41 and training was resumed from `last.pt`. It stopped early at epoch 46, because validation performance did not improve for 15 consecutive epochs. Weights: `models/exp_yolov8s_best.pt`. Details: `report/task4_model_improvement.md`.
Training started on Google Colab and was continued on Kaggle from a saved checkpoint until it reached 50 epochs. Weights: `models/baseline_best.pt`. Training arguments: `args.yaml`. Training metrics: `report/figures/results.csv`.

### Experiment: YOLOv8s

Same data and settings as the baseline, with one change: the model size (YOLOv8n to YOLOv8s).

```bash
python scripts/model_optimization.py --train
python scripts/model_optimization.py --resume path/to/last.pt    # resume an interrupted run
```

Training ran on Colab (Tesla T4). The Colab session disconnected around epoch 41 and training was resumed from `last.pt`. It stopped early at epoch 46, because validation performance did not improve for 15 consecutive epochs. Weights: `models/exp_yolov8s_best.pt`. Details: `report/task4_model_improvement.md`.

## Evaluation
## Evaluation

The full report is `report/task5_model_evaluation.md`.

```bash
python scripts/model_evaluation.py --weights models/baseline_best.pt
python scripts/model_evaluation.py --weights models/exp_yolov8s_best.pt
```

Settings: test split, image size 640, batch size 8, confidence 0.001, NMS IoU 0.7, CPU. The Task 4 report lists slightly different YOLOv8s test values from its own evaluation run; this README uses the Task 5 evaluation.

### Per-class results on the test set

| Class | Model | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---:|---:|---:|---:|
| Smoke | YOLOv8n | 81.19% | 75.34% | 81.21% | 49.73% |
| Smoke | YOLOv8s | 81.56% | 77.33% | 81.96% | 50.29% |
| Fire | YOLOv8n | 70.11% | 62.82% | 69.38% | 36.62% |
| Fire | YOLOv8s | 70.27% | 65.46% | 70.97% | 37.27% |

### Robustness

Three transformations were applied to copies of the test images (4,306 images each, original labels preserved):

- **Low lighting:** brightness reduced (alpha = 0.55).
- **Blur:** Gaussian blur (kernel 5 x 5, sigma = 1.2).
- **Fog:** synthetic white haze overlay (strength = 0.30), simulated by image blending.

```bash
python scripts/augmentation_on_test_dataset.py     # creates datasets/robustness
python scripts/robustness_testing.py
python scripts/error_analysis.py
python scripts/visualize_task5_results.py
```

| Model | Condition | Recall | mAP@50 |
|---|---|---:|---:|
| YOLOv8n | Low lighting | 67.59% | 74.76% |
| YOLOv8n | Blur | 67.72% | 75.00% |
| YOLOv8n | Fog | 68.13% | 74.24% |
| YOLOv8s | Low lighting | 70.69% | 76.06% |
| YOLOv8s | Blur | 70.68% | 76.05% |
| YOLOv8s | Fog | 69.50% | 75.60% |

### Errors (confidence 0.25, IoU 0.5, original test set)

| Model | False positives | False negatives |
|---|---:|---:|
| YOLOv8n | 1,372 | 1,480 |
| YOLOv8s | 1,490 | 1,359 |

YOLOv8s misses fewer objects but raises more false alarms. This trade-off should be considered before deployment.

![mAP@50 comparison](report/figures/task5_final/map50_comparison.png)
The full report is `report/task5_model_evaluation.md`.

```bash
python scripts/model_evaluation.py --weights models/baseline_best.pt
python scripts/model_evaluation.py --weights models/exp_yolov8s_best.pt
```

Settings: test split, image size 640, batch size 8, confidence 0.001, NMS IoU 0.7, CPU. The Task 4 report lists slightly different YOLOv8s test values from its own evaluation run; this README uses the Task 5 evaluation.

### Per-class results on the test set

| Class | Model | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---:|---:|---:|---:|
| Smoke | YOLOv8n | 81.19% | 75.34% | 81.21% | 49.73% |
| Smoke | YOLOv8s | 81.56% | 77.33% | 81.96% | 50.29% |
| Fire | YOLOv8n | 70.11% | 62.82% | 69.38% | 36.62% |
| Fire | YOLOv8s | 70.27% | 65.46% | 70.97% | 37.27% |

### Robustness

Three transformations were applied to copies of the test images (4,306 images each, original labels preserved):

- **Low lighting:** brightness reduced (alpha = 0.55).
- **Blur:** Gaussian blur (kernel 5 x 5, sigma = 1.2).
- **Fog:** synthetic white haze overlay (strength = 0.30), simulated by image blending.

```bash
python scripts/augmentation_on_test_dataset.py     # creates datasets/robustness
python scripts/robustness_testing.py
python scripts/error_analysis.py
python scripts/visualize_task5_results.py
```

| Model | Condition | Recall | mAP@50 |
|---|---|---:|---:|
| YOLOv8n | Low lighting | 67.59% | 74.76% |
| YOLOv8n | Blur | 67.72% | 75.00% |
| YOLOv8n | Fog | 68.13% | 74.24% |
| YOLOv8s | Low lighting | 70.69% | 76.06% |
| YOLOv8s | Blur | 70.68% | 76.05% |
| YOLOv8s | Fog | 69.50% | 75.60% |

### Errors (confidence 0.25, IoU 0.5, original test set)

| Model | False positives | False negatives |
|---|---:|---:|
| YOLOv8n | 1,372 | 1,480 |
| YOLOv8s | 1,490 | 1,359 |

YOLOv8s misses fewer objects but raises more false alarms. This trade-off should be considered before deployment.

![mAP@50 comparison](report/figures/task5_final/map50_comparison.png)

## Inference

`app/inference.py` provides the functions used by the interface:

```python
load_model(weights_path=None)                        # -> model
predict(model, image, conf=0.25, iou=0.45)           # -> (annotated_image, detections)
# image: PIL.Image or numpy RGB array
# detections: [{"class": "fire", "confidence": 0.87, "box": [x1, y1, x2, y2]}, ...]
```

Command line usage:

```bash
python app/inference.py --source path/to/image_or_folder --save
python app/inference.py --source image.jpg --weights models/exp_yolov8s_best.pt
```

With `--save`, annotated images are written to `report/figures/inference_samples/`.

**Which weights are used.** The selected model (YOLOv8s) is stored as `models/best.pt`, so it is loaded by default by `inference.py` and by the application. The other weights are kept for comparison: `models/baseline_best.pt` (YOLOv8n) and `models/exp_yolov8s_best.pt` (YOLOv8s, identical to `best.pt`). To use another model, pass `--weights <path>` to `inference.py`.

## Running the application

```bash
streamlit run app/app.py
```

The application has six pages:

| Page | What it does |
|---|---|
| Fire & Smoke Detection | Upload a JPG or PNG image and press the detect button (confidence 0.25, IoU 0.45). Shows the original and the annotated image, the number of detected objects, the detected classes, the status and a table with the confidence of each detection. |
| Dataset Validation | Shows the saved dataset validation reports (with CSV download buttons) and sample images. |
| Model Performance | Metrics at the best mAP@50 epoch, training curves and the training figures of the baseline run (`report/figures/results.csv`). |
| Model Evaluation | Test results of the baseline and YOLOv8s. Select one model to see its class metrics, evaluation curves and confusion matrices. |
| Robustness Analysis | Compares YOLOv8n and YOLOv8s under low lighting, blur and fog: overall and class-wise performance, with downloadable CSV reports. |
| Error Analysis Summary | False positives and false negatives of both models under the different conditions: error metrics, precision and recall, error type distribution, detailed error records and images with errors, with filters and CSV downloads. |

The detection page loads `models/best.pt` (YOLOv8s) through `load_model()` (see [Inference](#inference)). The repository also contains a dev container configuration (`.devcontainer/`) that installs the requirements and starts the application on port 8501.

## Reports

| File | Content |
|---|---|
| `report/task1_dataset_analysis.md` | Dataset analysis and validation |
| `report/task4_model_improvement.md` | YOLOv8n against YOLOv8s |
| `report/task5_model_evaluation.md` | Evaluation, robustness and error analysis |
| `report/figures/` | All plots, curves and CSV files |

## Limitations

- **Possible overlap between train and test.** Many images are frames from fixed surveillance cameras. Only exact duplicates were checked (none found), so near-identical frames may exist across splits. Test scores may therefore be higher than real-world performance, and the models were not tested on images from outside D-Fire.
- **Fire is the weaker class** for both models. Fire boxes are very small and fire-only images are rare.
- **The robustness tests are mild**, and the fog is simulated by image blending, so the results do not guarantee robustness under severe conditions or in real fog.
- **Inference speed was not benchmarked** between YOLOv8n and YOLOv8s, because the evaluation ran on CPU.
- **The robustness tests overlap with the training augmentation.** The augmented training images use brightness, contrast and blur changes, so the low-light and blur results are not fully independent of training.
- Smoke has no sharp boundary, so smoke boxes are partly subjective.

## Dataset source
## Dataset source

D-Fire dataset by Gaia, solutions on demand: <https://github.com/gaiasd/DFireDataset>. See the official page for the citation details.
