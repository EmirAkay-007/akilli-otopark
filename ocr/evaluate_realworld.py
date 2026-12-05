#!/usr/bin/env python3
"""Real-world test: recent listing photos (and own photos) the models cannot have seen.

The test-set scores (docs/sunum-notlari.md, section 8) come from a public Roboflow dataset, and
fast-plate-ocr's ready-made model may have been trained on some of the same photos. A photo
published after the model was released cannot be in its training data, so these photos show
how the system does on photos that are new to every part of it.

realworld/ (git-ignored: other people's plates) holds the photos and etiketler.csv:
    dosya,plaka,kaynak,mesafe,aci
    ilan_01.png,25ABC123,sahibinden 2026-12-05,orta,arkadan
Each photo goes through the same code as the app: PlateReader, then gate_reading (the biggest
box that is not noise is the plate of the car at the gate). Outcome per photo:
    correct  status ok and the right plate     (the app opens / closes the right record)
    wrong    status ok and another plate       (a record for the wrong car)
    review   the plate goes to the review queue (a person fixes it)
    missed   no plate box at all
Counts are printed next to the shares: with 20 photos one photo is 5 %.

    python ocr/evaluate_realworld.py           # scores
    python ocr/evaluate_realworld.py --blur    # also copies with every plate box blurred, for the slides

Output: results/realworld/test_metrics.csv (model_metrics layout, read by
database/import_metrics.py), results/realworld/breakdown.csv (counts by angle, distance, source),
both without plate texts; realworld/tahminler.csv with the plates (git-ignored).
"""
import csv
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import ImageFilter, ImageOps, Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset                                                         # noqa: E402
from pipeline import PlateReader, gate_reading                         # noqa: E402
from plate_rules import clean, is_valid                                # noqa: E402

DATA = dataset.ROOT / "realworld"
OUT = dataset.ROOT / "results" / "realworld"
OUTCOMES = ("correct", "wrong", "review", "missed")


def open_photo(path):
    """As the app opens an upload: EXIF rotation applied (phone photos), RGB."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def blurred(photo, readings):
    out = photo.copy()
    for r in readings:
        x1, y1, x2, y2 = (round(v) for v in r.box)
        px, py = (x2 - x1) // 6, (y2 - y1) // 4
        box = (max(0, x1 - px), max(0, y1 - py), min(out.width, x2 + px), min(out.height, y2 + py))
        region = out.crop(box)
        out.paste(region.filter(ImageFilter.GaussianBlur(max(region.size) / 6)), box[:2])
    return out


def main():
    blur = "--blur" in sys.argv[1:]
    with open(DATA / "etiketler.csv", newline="", encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    for row in labels:
        row["plaka"] = clean(row["plaka"])
        if not is_valid(row["plaka"]):
            raise SystemExit(f"{row['dosya']}: label {row['plaka']} is not a valid Turkish plate")
        if not (DATA / row["dosya"]).is_file():
            raise SystemExit(f"{row['dosya']}: no such photo in {DATA}")
    print(f"{len(labels)} photos, {len({r['plaka'] for r in labels})} different cars")

    reader = PlateReader()
    reader.read(open_photo(DATA / labels[0]["dosya"]))                 # warm-up: CUDA kernels, OCR session
    if blur:
        (DATA / "bulanik").mkdir(exist_ok=True)
    rows, ms = [], []
    for row in labels:
        photo = open_photo(DATA / row["dosya"])
        readings = reader.read(photo)
        ms.append(reader.last_ms_det + sum(r.ms_ocr for r in readings))
        gate, _ = gate_reading(readings)
        if gate is None:
            outcome = "missed"
        elif gate.status == "review":
            outcome = "review"
        else:
            outcome = "correct" if gate.plate == row["plaka"] else "wrong"
        rows.append({**row, "okunan": (gate.plate or "") if gate else "", "ham": gate.raw if gate else "",
                     "durum": gate.status if gate else "", "ocr_guven": round(gate.ocr_conf, 3) if gate else "",
                     "yolo_guven": round(gate.det_conf, 3) if gate else "", "kutu_sayisi": len(readings),
                     "sonuc": outcome})
        if blur:
            blurred(photo, readings).save(DATA / "bulanik" / f"{Path(row['dosya']).stem}.jpg", quality=90)

    n = len(rows)
    count = Counter(r["sonuc"] for r in rows)
    print(f"\n{'':24}{'photos':>7}  " + "  ".join(f"{o:>8}" for o in OUTCOMES))
    print(f"{'all':24}{n:>7}  " + "  ".join(f"{count[o]:>8}" for o in OUTCOMES))
    print(f"{'':24}{'':>7}  " + "  ".join(f"{count[o] / n:>8.0%}" for o in OUTCOMES))
    breakdown = []
    for field in ("aci", "mesafe", "kaynak"):
        groups = defaultdict(Counter)
        for r in rows:
            groups[r[field]][r["sonuc"]] += 1
        for value, c in sorted(groups.items()):
            total = sum(c.values())
            print(f"{field + ' ' + value:<24.24}{total:>7}  " + "  ".join(f"{c[o]:>8}" for o in OUTCOMES))
            breakdown.append(dict(group=field, value=value, photos=total, **{o: c[o] for o in OUTCOMES}))
    for r in rows:
        if r["sonuc"] != "correct":
            print(f"  {r['dosya']}: {r['sonuc']} (read {r['ham'] or '-'}, {r['kutu_sayisi']} boxes)")
    print(f"ms per photo, median {statistics.median(ms):.1f}")

    OUT.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now().isoformat(timespec="seconds")
    metrics = {"photos": n, **{o: count[o] / n for o in OUTCOMES}, "ms_photo_median": statistics.median(ms)}
    with open(OUT / "test_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "model_name", "metric", "value", "dataset_split", "run_ts"])
        for k, v in metrics.items():
            w.writerow(["realworld", "yolo26n+plateocr", k, round(v, 4), "test", run_ts])
    with open(OUT / "breakdown.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(breakdown[0]))
        w.writeheader()
        w.writerows(breakdown)
    with open(DATA / "tahminler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {(OUT / 'test_metrics.csv').relative_to(dataset.ROOT)}, "
          f"{(OUT / 'breakdown.csv').relative_to(dataset.ROOT)}"
          + (f", blurred copies in {(DATA / 'bulanik').relative_to(dataset.ROOT)}/" if blur else ""))


if __name__ == "__main__":
    main()
