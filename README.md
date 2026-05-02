# Plastic Detection and Classification System

Pipeline for training and recognizing plastic types from images. The app now supports the folder dataset in `data/`
with classes `HDPE`, `LDPA`, `Other`, `PET`, `PP`, `PS`, and `PVC`. The older YOLO detection workflow is still
available for bounding-box datasets.

## Environment

This project is built for Python 3.10. The installable Python libraries are listed in `requirements.txt`.

Main libraries used:

- `ultralytics` and `torch` for YOLOv8 classification/training
- `flask`, `flask-sqlalchemy`, `python-dotenv`, and `waitress` for the web app
- `opencv-python`, `Pillow`, and `numpy` for image handling
- `pandas`, `matplotlib`, `seaborn`, and `scikit-learn` for metrics and analysis
- `mlflow` for experiment tracking
- `pytest` for tests

Recommended setup on a new machine:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you are using the original local Conda environment, you can also run:

```powershell
C:/Users/rajas/anaconda3/envs/end310/python.exe --version
C:/Users/rajas/anaconda3/envs/end310/python.exe -m pip install -r requirements.txt
```

Run smoke tests:

```powershell
python -m pytest -p no:cacheprovider
```

Optional Conda environment:

```powershell
conda env create -f environment.yml
conda activate plastic-detection
```

If the other person only wants to run the web app, give them either:

- the trained model at `runs/classify/plastic_type_classifier/weights/best.pt`, or
- the `data/` folder so they can train it themselves.

Copy `.env.example` to `.env` and keep:

```text
PLASTIC_TASK=classify
PLASTIC_MODEL_PATH=runs/classify/plastic_type_classifier/weights/best.pt
PLASTIC_TOP_K=5
```

## Plastic Type Recognition Dataset

Your folder dataset should use this structure:

```text
data/
  train/<class_name>/*.jpg
  validation/<class_name>/*.jpg
  test/<class_name>/*.jpg
```

Train the classifier:

```powershell
python scripts/train_classifier.py --config configs/train_classifier.yaml
```

The script mirrors `data/validation` to the Ultralytics-required `val` split under `data/processed/plastic_cls`
and writes the trained model to:

```text
runs/classify/plastic_type_classifier/weights/best.pt
```

Recognize plastic type from images:

```powershell
python scripts/recognize.py --images data/test/PET/IMG20220210145920.jpg
```

## Detection Dataset Preparation

For bounding-box detection, place raw Kaggle or open-source datasets under `data/raw/`. Supported annotation inputs include Pascal VOC XML and COCO JSON. Labels are normalized through `configs/classes.yaml`.

Run:

```powershell
python scripts/prepare_dataset.py --raw-root data/raw --output-root data/processed/plastic_yolo
```

The prepared YOLO layout is:

```text
data/processed/plastic_yolo/
  images/train
  images/val
  images/test
  labels/train
  labels/val
  labels/test
  dataset.yaml
```

## Training

Baseline:

```powershell
python scripts/train.py --config configs/train_baseline.yaml
```

Augmented and tuned experiments:

```powershell
python scripts/train.py --config configs/train_augmented.yaml
python scripts/train.py --config configs/train_tuned.yaml
```

Outputs include `best.pt`, `last.pt`, `results.csv`, plots, and MLflow logs.

## Evaluation

```powershell
python scripts/evaluate.py --model runs/detect/plastic_yolov8_baseline/weights/best.pt --data data/processed/plastic_yolo/dataset.yaml
```

Evaluation stores mAP metrics, precision, recall, F1, confusion matrix, and error-analysis CSV in `results/evaluation/`.

## Inference

```powershell
python scripts/infer.py --model runs/detect/plastic_yolov8_baseline/weights/best.pt --images data/sample_images/example.jpg
```

## Flask App

Create `.env` from `.env.example`. For plastic type recognition, use:

```text
PLASTIC_TASK=classify
PLASTIC_MODEL_PATH=runs/classify/plastic_type_classifier/weights/best.pt
```

Then run:

```powershell
python run.py
```

Web UI: `http://localhost:5000`

REST API:

```powershell
curl -X POST -F "image=@data/sample_images/example.jpg" http://localhost:5000/predict
```

Webcam demo:

```powershell
python scripts/webcam.py --model runs/detect/plastic_yolov8_baseline/weights/best.pt
```

## ONNX Export

```powershell
python scripts/export_onnx.py --model runs/detect/plastic_yolov8_baseline/weights/best.pt
```

## Docker

```powershell
docker build -t plastic-detection .
docker run -p 5000:5000 --env-file .env plastic-detection
```

## Research Notes

- Fixed seeds are applied in training and dataset preparation.
- MLflow logs hyperparameters, metrics, and artifacts.
- `configs/classes.yaml` centralizes class aliases, making future classes easy to add.
- `plastic_detection/modeling/explainability.py` marks the Grad-CAM extension point.
- SQLite persistence stores image path, prediction JSON, and timestamp.
