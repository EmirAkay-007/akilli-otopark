# Akıllı Otopark — Smart Parking with Turkish Licence Plate Recognition

**A gate-based parking system: the photo of the car at the gate goes through plate detection and plate-specific OCR, opens or closes a parking record in MySQL, and a time-series model forecasts tomorrow's occupancy.**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![MySQL 8](https://img.shields.io/badge/MySQL-8.0-4479A1?logo=mysql&logoColor=white)
![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue)

**Introduction to Intelligent Systems term project · Atatürk University · Fall 2026** · YOLO26n · fast-plate-ocr · SARIMA · XGBoost · SHAP · MySQL 8 · Streamlit

![Reading a plate at the gate: the car at the gate enters, the car in the background is ignored](docs/ekran/01_giris.png)

## What it does

1. **A photo of the car at the gate** is uploaded, with the gate set to entry, exit or automatic.
2. **YOLO26n finds every plate** in the photo.
3. **The car at the gate is picked:** a gate camera looks at one car and the nearest plate looks the biggest, so the biggest box that is not noise is processed; the others are shown but not recorded.
4. **fast-plate-ocr reads the plate**, cropped from the full-resolution photo.
5. **Turkish plate rules check the text** (province code 01–81, letter and digit groups) and fix at most one character.
6. **A confident, valid reading opens or closes a record.** The fee is 10 TL per started hour; a second reading of the same car within 18 seconds is ignored.
7. **Anything else goes to the review queue.** An attendant sees the crop, fixes the plate or rejects it. A wrong record is worse than a few seconds of manual work.
8. **Everything is stored in MySQL:** every reading, every record, the occupancy history, the forecasts and the scores of every model.
9. **The forecast tab** shows the next-day occupancy forecast of three models against the actual values, on public data from Birmingham.

| Review queue: the attendant sees the crop | Records and occupancy history | Next-day occupancy forecast |
|---|---|---|
| ![Review queue](docs/ekran/04_kuyruk.png) | ![Records](docs/ekran/08_kayitlar.png) | ![Forecast](docs/ekran/09_tahmin.png) |

## Methods compared

Every stage compares at least two methods. For the OCR and the forecast, settings are chosen on the validation split by a rule fixed before the search, and the test split is measured once. The two detectors were nearly equal on validation, so the choice between them rests on the test results and on what the rest of the pipeline needs.

| Stage | Compared | Chosen | Why |
|---|---|---|---|
| Plate detection | YOLO26n, YOLO11n | **YOLO26n** | Fewer missed plates (a missed plate is a lost record), tighter boxes for the OCR, faster on CPU |
| Character reading | EasyOCR, Tesseract (general purpose) and fast-plate-ocr (trained on plates only) | **fast-plate-ocr** | 94.4 % of plates read exactly, against 25 % and 22 %; also the fastest |
| Occupancy forecast | Naive (same slot yesterday), SARIMA, XGBoost | **XGBoost** | Lowest error; SHAP shows what drives it |

## Results

All numbers are measured on data the models never saw during training or tuning. The full measurements, with the reasoning behind every decision, are in the presentation notes ([`docs/sunum-notlari.md`](docs/sunum-notlari.md), in Turkish).

**Plate detection** · test set, 372 images / 468 plates

| | Precision | Recall | mAP50 | mAP50-95 | CPU ms / image |
|---|---|---|---|---|---|
| **YOLO26n** | 0.954 | **0.940** | 0.980 | **0.844** | **28.4** |
| YOLO11n | **0.973** | 0.930 | 0.981 | 0.838 | 31.8 |

**Character reading** · 231 readable test plates, labelled by hand

| | Exact plate | Character error rate | ms / plate |
|---|---|---|---|
| EasyOCR | 24.7 % | 0.353 | 9.8 (GPU) |
| Tesseract | 21.6 % | 0.466 | 67.7 (CPU) |
| **fast-plate-ocr** | **94.4 %** | **0.008** | **7.4 (CPU)** |

**Whole system** (YOLO26n box → fast-plate-ocr → plate rules)

| | Photos | Correct | Wrong | To review | Missed |
|---|---|---|---|---|---|
| Test set (231 plates) | 166 | 90.0 % | 4.3 % | 3.9 % | 1.7 % |
| Real world: listing photos published in the week before 5 December 2026 | 13 | 11 | 0 | 2 | 0 |

The real-world photos were published after the OCR model was released, so it cannot have seen them. Both photos sent to review were tractors: one plate read with a wrong digit but low confidence (0.59 < 0.70), so no wrong record was opened; the other was small, dirty and seen at an angle.

**Occupancy forecast** · test period 6–19 December 2016, 28 car parks, one day ahead; error in percentage points of occupancy

| | MAE | RMSE | MAPE |
|---|---|---|---|
| Naive (same slot yesterday) | 9.45 | 15.91 | 25.8 % |
| SARIMA(1,0,0)(1,1,1)₁₈ + weekend flag | 8.10 | 11.70 | 34.9 % |
| **XGBoost** | **5.38** | **8.68** | **14.9 %** |

SHAP: the strongest feature is the occupancy at the same time slot one week earlier. When that week is missing (a gap in the data), the XGBoost error rises from 4.2 to 11.8 points.

## How it is built

```mermaid
flowchart LR
    P["Photo at the gate"] --> Y["YOLO26n<br/>plate boxes"]
    Y --> G["Gate rule<br/>biggest box that is not noise"]
    G --> O["fast-plate-ocr<br/>full-resolution crop"]
    O --> R{"Plate rules<br/>valid and confidence ≥ 0.7?"}
    R -->|yes| E["Entry / exit<br/>fee, double-read guard"]
    R -->|no| Q["Review queue<br/>attendant fixes or rejects"]
    Q -->|approved| E
    E --> DB[("MySQL")]
    Q --> DB
    B["UCI Parking Birmingham"] --> DB
    DB --> F["Naive · SARIMA · XGBoost<br/>next-day occupancy"]
    F --> DB
    DB --> S["Streamlit interface"]
```

1. **Detect first, then read.** The OCR sees only the plate box, not the dealer name on the plate frame or the rest of the car.
2. **Crop from the full-resolution photo.** YOLO works on a 640-pixel copy; the plate is cut from the original, because the OCR needs every pixel.
3. **Layered safety.** On the test set, 73 boxes matched no labelled plate; the plate rules and the confidence threshold stopped 70 of them, and the 3 that passed were real, unlabelled background plates.
4. **A noise filter keeps the review queue short.** Boxes with YOLO confidence below 0.4 and no valid plate are not queued. On the validation set this drops 15 background boxes and 1 of 204 readable plates; the rule (keep it if it drops at most 1 %) was fixed before measuring.
5. **Occupancy is counted from the records**, through the `anlik_doluluk` view, not kept in a counter that could drift.
6. **The interface works with Streamlit's execution model.** Streamlit runs the whole script again on every click, so a photo is processed only in the run started by the button and the result is kept in the session; otherwise every click would record the same car again.

### Data model

```mermaid
erDiagram
    tespitler ||--o| arac_kayitlari : "opens (giris_tespit_id)"
    tespitler ||--o| arac_kayitlari : "closes (cikis_tespit_id)"
    doluluk_verisi }o..o{ doluluk_tahminleri : "same otopark_kodu"
    tespitler {
        int id PK
        datetime zaman
        varchar kaynak
        enum kapi "GIRIS / CIKIS / NULL"
        int x1_y1_x2_y2 "plate box, four columns"
        decimal yolo_guven
        varchar ocr_ham "OCR output"
        varchar plaka "after the rules"
        decimal ocr_guven
        enum durum "OK / ONAY_BEKLIYOR / ONAYLANDI / REDDEDILDI"
        varchar onaylanan_plaka
    }
    arac_kayitlari {
        int id PK
        varchar plaka
        datetime giris_saati
        datetime cikis_saati
        decimal ucret
        enum durum "ICERIDE / CIKIS_YAPTI"
        int giris_tespit_id FK
        int cikis_tespit_id FK
    }
    otopark_durumu {
        int id PK
        varchar otopark_adi
        int toplam_kapasite
        decimal saatlik_ucret
    }
    doluluk_loglari {
        int id PK
        datetime kayit_zamani
        int doluluk_sayisi
        decimal doluluk_orani
    }
    doluluk_verisi {
        int id PK
        varchar otopark_kodu UK
        datetime zaman UK
        int kapasite
        int doluluk
    }
    doluluk_tahminleri {
        int id PK
        varchar otopark_kodu
        varchar model_adi
        datetime hedef_zaman
        double tahmin "vehicles"
        double gercek
    }
    model_metrikleri {
        int id PK
        varchar gorev
        varchar model_adi
        varchar metrik
        double deger
        varchar veri_bolumu
        datetime calisma_zamani
    }
```

| Table | Holds |
|---|---|
| `tespitler` | every plate read at a gate: box, confidences, raw and corrected text, review status |
| `arac_kayitlari` | parking records; each points to the readings that opened and closed it |
| `otopark_durumu` | the car park: capacity, hourly fee |
| `doluluk_loglari` | the system's own occupancy history, written after every entry and exit |
| `doluluk_verisi` | raw time-series data; the forecasting models read it from here |
| `doluluk_tahminleri` | forecasts of the three models with the actual values |
| `model_metrikleri` | scores of every model, by task, split and run |
| `anlik_doluluk` (view) | cars inside, free spaces and occupancy rate, counted from the open records |

The same schema as MySQL Workbench 8.0.47 reverse-engineers it from the running database. The only foreign keys are the two from `arac_kayitlari` to `tespitler`; the time-series tables are linked by the value of `otopark_kodu`, without a foreign key.

![ER diagram of the running database, reverse-engineered by MySQL Workbench 8.0.47](docs/er-diyagrami.svg)

### Example queries

```sql
-- Cars inside and the fee they would pay now (10 TL per started hour)
SELECT k.plaka, k.giris_saati,
       CEIL(GREATEST(TIMESTAMPDIFF(SECOND, k.giris_saati, NOW()), 1) / 3600) * o.saatlik_ucret AS ucret_simdi
FROM arac_kayitlari k
JOIN otopark_durumu o ON o.id = 1
WHERE k.durum = 'ICERIDE';

-- Readings waiting for an attendant
SELECT id, zaman, kaynak, ocr_ham, ocr_guven
FROM tespitler
WHERE durum = 'ONAY_BEKLIYOR'
ORDER BY id;

-- Each record with the photos that opened and closed it
SELECT k.plaka, k.giris_saati, k.cikis_saati, k.ucret,
       g.kaynak AS giris_fotografi, c.kaynak AS cikis_fotografi
FROM arac_kayitlari k
JOIN tespitler g ON g.id = k.giris_tespit_id
LEFT JOIN tespitler c ON c.id = k.cikis_tespit_id
ORDER BY k.id DESC;

-- Forecast error of each model in vehicles, from the stored predictions
SELECT model_adi, ROUND(AVG(ABS(tahmin - gercek)), 1) AS mae_arac, COUNT(*) AS olcum
FROM doluluk_tahminleri
WHERE gercek IS NOT NULL
GROUP BY model_adi
ORDER BY mae_arac;

-- Latest test score of every model (the comparison tables in the interface use this)
SELECT m.gorev, m.model_adi, m.metrik, m.deger
FROM model_metrikleri m
JOIN (SELECT gorev, model_adi, MAX(calisma_zamani) AS son
      FROM model_metrikleri WHERE veri_bolumu = 'test'
      GROUP BY gorev, model_adi) s
  ON s.gorev = m.gorev AND s.model_adi = m.model_adi AND s.son = m.calisma_zamani
WHERE m.veri_bolumu = 'test' AND m.metrik IN ('mAP50_95', 'exact_rules', 'correct', 'mae')
ORDER BY m.gorev, m.model_adi;
```

## Data

| Data | Source | Licence | In this repository |
|---|---|---|---|
| Plate detection images | [License Plates of Vehicles in Turkey](https://universe.roboflow.com/tr-plaka-recognition/license-plates-of-vehicles-in-turkey-s3tbj-s5lcc/dataset/1) (tr-plaka-recognition, v1) and [Turkish Number Plates](https://universe.roboflow.com/plakatanima-vnt3k/turkish-number-plates/dataset/2) (plakatanima, v2), Roboflow Universe | CC BY 4.0 | No: download into `detection/data/raw/` |
| Merged detection set | the two sets above, one `plate` class, near-duplicates across splits removed | | Built by `detection/prepare_data.py`: 8,007 / 581 / 372 images (train / val / test) |
| OCR ground truth | the test plates (250, of which 231 readable) and the validation plates (204 readable) of the tr-plaka-recognition photos, typed by hand | | No: contains real plate numbers |
| Occupancy data | [Parking Birmingham](https://doi.org/10.24432/C51K5Z), D. Stolfi, UCI Machine Learning Repository (2017), from Birmingham City Council open data | CC BY 4.0; raw data under the UK Open Government Licence | No: download into `forecast/data/` |
| Real-world photos | 13 screenshots of car listings published in the week before 5 December 2026 | | No: real plates (`realworld/` is git-ignored) |
| Demo photos | drawn by a script, plate numbers invented | | Yes: `docs/demo/` |

Readable plate images and plate texts are kept out of this public repository; plates belonging to other people are blurred in the presentation.

## Getting started

**Requirements**
- Ubuntu 24.04 (other Linux distributions should work; Windows needs the PyTorch note below)
- Python 3.12
- MySQL 8.0
- An NVIDIA GPU is optional: everything runs on CPU, YOLO26n takes about 28 ms per photo there.

**Set up**

1. Clone the repository and install the Python packages (versions are pinned).
   ```bash
   git clone https://github.com/EmirAkay-007/akilli-otopark.git
   cd akilli-otopark
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   pip install --no-deps -r requirements-nodeps.txt
   ```
   - If ROS 2 is sourced in the shell, run `unset PYTHONPATH` before activating the environment.
   - fast-plate-ocr and EasyOCR download their models on first use.
   - Tesseract is only needed to repeat the OCR comparison: `sudo apt install tesseract-ocr`.
   - On Windows, install `torch` and `torchvision` from the PyTorch index first; the default Windows wheel runs on CPU only.
2. Create the database and a user that can reach only this database.
   ```bash
   sudo apt install mysql-server
   sudo mysql < database/schema.sql
   sudo mysql -e "CREATE USER 'otopark'@'localhost' IDENTIFIED BY 'choose-a-password';
                  GRANT ALL PRIVILEGES ON akilli_otopark.* TO 'otopark'@'localhost';"
   ```
3. Put the connection settings in `.env` at the repository root. The file is git-ignored, so the password never reaches the repository.
   ```
   MYSQL_HOST=localhost
   MYSQL_PORT=3306
   MYSQL_USER=otopark
   MYSQL_PASSWORD=choose-a-password
   MYSQL_DATABASE=akilli_otopark
   ```
4. Load the measured scores into `model_metrikleri`.
   ```bash
   python database/import_metrics.py
   ```
5. Optional, for the forecast tab: download the occupancy data, load it into `doluluk_verisi` and run the three models. Training writes the forecasts and the scores to MySQL and the plots to `results/forecast/`; it takes a few minutes (the SARIMA search runs in parallel on all CPU cores).
   ```bash
   mkdir -p forecast/data
   curl -fL -o forecast/data/parking_birmingham.zip "https://archive.ics.uci.edu/static/public/482/parking+birmingham.zip"
   python -m zipfile -e forecast/data/parking_birmingham.zip forecast/data/
   python database/import_birmingham.py
   python forecast/train_forecast.py
   ```
6. Start the interface and open <http://localhost:8501>.
   ```bash
   streamlit run app/app.py
   ```
   Try it with the photos in `docs/demo/`: `iki_arac.jpg` (two cars, only the one at the gate enters), `bulanik_34AB1234.jpg` (goes to the review queue), then `arac_25ERZ123.jpg` with the gate set to exit.

The steps above were verified on Ubuntu 24.04 with Python 3.12.3 and MySQL 8.0.46.

**Repeating the measurements** (needs the datasets above)

| Script | Measures |
|---|---|
| `detection/prepare_data.py`, `detection/train.py`, `detection/evaluate.py` | merging the datasets, training and testing YOLO26n and YOLO11n |
| `ocr/label_plates.py` | the hand-labelling tool for the OCR ground truth |
| `ocr/tune_ocr.py`, `ocr/evaluate_ocr.py` | choosing OCR settings on validation, testing the three engines |
| `ocr/evaluate_e2e.py` | the whole pipeline on the test photos |
| `ocr/evaluate_noise_filter.py` | what the review-queue noise filter costs, on validation |
| `ocr/evaluate_realworld.py` | the real-world photos (`--blur` makes blurred copies for slides) |
| `forecast/train_forecast.py` | naive, SARIMA and XGBoost: search on validation, test, SHAP |

## Project structure

```
app/
├── app.py                      Streamlit interface (four tabs)
└── static/fonts/               IBM Plex Sans, served locally so the interface works offline
.streamlit/config.toml          light theme, fonts
database/
├── schema.sql                  tables, the anlik_doluluk view
├── veritabani.py               entry / exit logic, fees, review queue
├── connection.py               settings from .env
└── import_*.py                 loading scores and occupancy data
detection/                      dataset preparation, YOLO training and testing, trained weights
ocr/
├── pipeline.py                 photo → plates, and the gate rule (shared by the interface and the tests)
├── plate_rules.py              Turkish plate format and corrections
├── engines.py                  the three OCR engines behind one interface
└── evaluate_*.py               measurements
forecast/                       data preparation, SARIMA, XGBoost, training and testing
results/                        scores and plots used in the report
docs/
├── sunum-notlari.md            presentation notes: every measurement and decision (Turkish)
├── ekran/                      interface screenshots
└── demo/                       demo photos with invented plates
```

## How this meets the course requirements

| Requirement | Where |
|---|---|
| Python | the whole project |
| Database: raw data read from it; predictions, metrics and timestamps written back | the models read `doluluk_verisi`; readings go to `tespitler`, records to `arac_kayitlari`, forecasts to `doluluk_tahminleri`, scores to `model_metrikleri`, each with timestamps |
| At least two algorithms compared (three, grid search and SHAP as a bonus) | two detectors, three OCR engines, three forecasting models; settings searched on validation (96 OCR settings, 8 SARIMA candidates, 12 XGBoost settings); SHAP for XGBoost |
| Interface | Streamlit, `app/app.py` |
| ER diagram and example SQL queries | [Data model](#data-model) above |
| Data specific to Turkey | Turkish licence plates and plate rules; real-world photos from Turkish car listings |

## Known limitations

This is a course project; its current limits, stated openly:

- **One car per photo.** The gate rule assumes a gate camera; in a photo of a whole parking lot only the biggest plate is processed.
- **Photos, not a live camera.** Plates are read from uploaded photos; there is no video stream yet.
- **The double-read guard is 18 seconds**, short enough to show an exit in the demo. With the gate set to automatic, a car read again after 18 seconds counts as leaving; setting the gate to entry or exit catches this as a warning.
- **Small and far plates are harder:** plates narrower than 100 pixels are read exactly 77.8 % of the time, wider ones 95–98 %.
- **The real-world test is small:** 13 daytime listing photos of 8 vehicles, two photos per car for most of them.
- **The forecast is trained on Birmingham data from 2016**, not on this car park, which has only the few days of records the system itself creates.
- The interface has no user accounts, covers a single car park and is in Turkish only.
- Tested only on Ubuntu 24.04.

## Team

**Hüseyin Emir Akay** ([@EmirAkay-007](https://github.com/EmirAkay-007)) · Computer Engineering, Atatürk University
Plate detection, OCR, plate rules, forecasting, integration and the report.

Thanks to [@eyyupoglutahamert](https://github.com/eyyupoglutahamert) for his help with the database layer and the Streamlit interface.

## License

The code and the trained weights in `detection/weights/` are released under the [GNU Affero General Public License v3.0](LICENSE), because the project is built on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which uses the same licence.

Other parts keep their own terms: the plate datasets are CC BY 4.0 (their authors on Roboflow Universe), the occupancy data CC BY 4.0 (D. Stolfi, UCI) with raw data under the UK Open Government Licence (Birmingham City Council), fast-plate-ocr is MIT, and the IBM Plex Sans font is under the SIL Open Font License 1.1 ([`app/static/fonts/LICENSE.txt`](app/static/fonts/LICENSE.txt)).
