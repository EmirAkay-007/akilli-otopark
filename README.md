# akilli-otopark

Smart parking system with Turkish licence plate recognition (ANPR).
Term project for *Introduction to Intelligent Systems*, Atatürk University, Fall 2026.

> Work in progress.

## What it does

```
camera / photo
   │
   ▼
YOLO ─────────── finds the plate in the image
   │  crop + preprocess
   ▼
OCR ──────────── reads the characters
   │
   ▼
plate rules ──── checks and corrects the text against the Turkish plate format
   │
   ▼
entry / exit ─── opens or closes a parking record, updates occupancy
   │
   ▼
MySQL ◄───────── occupancy forecast (time series)
   │
   ▼
Streamlit dashboard
```

## Methods compared

| Stage | Model A | Model B | Metrics |
|---|---|---|---|
| Plate detection | YOLO26n | YOLO11n | mAP50, mAP50-95, precision, recall, ms/image |
| Character reading | EasyOCR, Tesseract (general-purpose) | fast-plate-ocr (trained on licence plates) | exact plate match, CER, ms/plate |
| Occupancy forecast | SARIMA | XGBoost | MAE, RMSE, MAPE |

## Repository layout

| Folder | Contents |
|---|---|
| `detection/` | YOLO training and evaluation, trained weights |
| `database/` | MySQL schema and data access |
| `ocr/` | OCR engines and Turkish plate rules |
| `forecast/` | Occupancy forecasting models |
| `app/` | Streamlit interface |
| `results/` | Metrics and plots used in the report |

## Data

- Plate detection: open Turkish licence plate datasets from Roboflow Universe (CC BY 4.0)
- Occupancy forecast: [Parking Birmingham](https://archive.ics.uci.edu/dataset/482/parking+birmingham), UCI Machine Learning Repository
- Real-world check: a small set of photos taken in Erzurum

## Setup

Tested on Ubuntu 24.04 with Python 3.12 and an NVIDIA RTX 4060 Laptop GPU (driver 580).

```bash
sudo apt install tesseract-ocr        # Tesseract 5.3.4 on Ubuntu 24.04
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -r requirements-nodeps.txt
```

- On Linux the PyTorch wheel from PyPI ships its own CUDA libraries, so only the NVIDIA driver is needed.
- If ROS 2 is sourced in the shell, run `unset PYTHONPATH` before activating the environment.
- EasyOCR and fast-plate-ocr download their models on first use (`~/.EasyOCR/`, `~/.cache/fast-plate-ocr/`).
- On Windows, install `torch` and `torchvision` from the PyTorch index first; the default Windows wheel runs on CPU only.

### Occupancy data

The forecasting data is downloaded by hand and kept out of git. The import loads the rows as they are into the `doluluk_verisi` table (MySQL settings in `.env`); running it again adds nothing new.

```bash
mkdir -p forecast/data
curl -fL -o forecast/data/parking_birmingham.zip "https://archive.ics.uci.edu/static/public/482/parking+birmingham.zip"
python -m zipfile -e forecast/data/parking_birmingham.zip forecast/data/
python database/import_birmingham.py
python forecast/train_forecast.py     # naive, SARIMA and XGBoost: validation, test, results to MySQL and results/forecast/
```
