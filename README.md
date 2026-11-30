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
| Character reading | EasyOCR | Tesseract | exact plate match, CER, ms/plate |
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
