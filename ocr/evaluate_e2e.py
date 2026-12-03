#!/usr/bin/env python3
"""Score the whole system on the test photos: YOLO26n box -> fast-plate-ocr -> plate rules.

Same 166 photos and 231 readable plates as ocr/evaluate_ocr.py, but the plate is now cropped
from the box YOLO26n finds instead of the labelled box. Each found box is matched to a
labelled plate (IoU >= 0.3, most confident box first; plates never overlap each other,
so a looser match than detection's 0.5 still pairs the right two, and a box that is a little
too tight or loose but read correctly is not counted as missed). For every readable plate:

    missed    YOLO found no box on it
    correct   status ok and the right plate          (a record is opened for the right car)
    wrong     status ok and a different plate        (a record is opened for the wrong car)
    review    status review                          (a person checks it)

Boxes that match no free labelled plate are false detections, split into
    duplicate   a second box on a plate that already has one
    elsewhere   no labelled plate there (background, or a plate the labellers skipped)
and the ones that would still pass as a valid plate ("ok") are what could open a record out
of nothing. Their crops are saved to /tmp/e2e_false/ for a look (not kept in the repo).
Boxes on plates labelled unreadable are left out of both. Time per photo: YOLO (GPU) plus
fast-plate-ocr (CPU) for every box in it, one photo at a time after a warm-up.

    python ocr/evaluate_e2e.py

Output: results/e2e/test_metrics.csv (model_metrics layout) and, with the plate texts,
ocr/data/e2e_predictions.csv (git-ignored).
"""
import csv
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset                                                         # noqa: E402
from engines import MIN_CONF                                           # noqa: E402
from pipeline import PlateReader                                       # noqa: E402

IOU_MIN = 0.3
OUT = dataset.ROOT / "results" / "e2e"


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def main():
    with open(dataset.ROOT / "ocr" / "data" / "gt_test.csv", newline="") as f:
        labels = {(r["image"], int(r["box"])): r for r in csv.DictReader(f)}
    by_photo = defaultdict(list)
    for p in dataset.plates("test"):
        if p.key in labels:
            by_photo[p.source].append(p)
    readable = sum(labels[p.key]["status"] == "ok" for ps in by_photo.values() for p in ps)
    print(f"{len(by_photo)} photos, {readable} readable plates")

    reader = PlateReader()
    first = next(iter(by_photo))
    reader.read(dataset.open_rgb(first))                              # warm-up: CUDA kernels, OCR session

    outcome = {}                     # plate key -> missed / correct / wrong / review
    false = defaultdict(lambda: [0, 0])  # kind -> [boxes, passed as ok]
    false_conf = []
    crops_dir = Path("/tmp/e2e_false")
    crops_dir.mkdir(exist_ok=True)
    for old in crops_dir.glob("*.jpg"):
        old.unlink()
    ms_photo, ms_det, rows = [], [], []
    for source, plates in by_photo.items():
        photo = dataset.open_rgb(source)
        readings = reader.read(photo)
        ms_det.append(reader.last_ms_det)
        ms_photo.append(reader.last_ms_det + sum(r.ms_ocr for r in readings))
        W, H = photo.size
        gt_boxes = {p.key: dataset.pixel_box(p.xywh, (W, H)) for p in plates}
        free = set(gt_boxes)
        for r in readings:                                            # most confident box first
            best = max(free, key=lambda k: iou(r.box, gt_boxes[k]), default=None)
            if best is not None and iou(r.box, gt_boxes[best]) >= IOU_MIN:
                free.discard(best)
                label = labels[best]
                if label["status"] != "ok":
                    continue                                          # unreadable plate: not scored
                if r.status == "review":
                    outcome[best] = "review"
                else:
                    outcome[best] = "correct" if r.plate == label["plate"] else "wrong"
                rows.append(dict(image=best[0], box=best[1], gt=label["plate"], raw=r.raw, plate=r.plate or "",
                                 status=r.status, outcome=outcome[best], ocr_conf=round(r.ocr_conf, 3),
                                 det_conf=round(r.det_conf, 3), iou=round(iou(r.box, gt_boxes[best]), 3)))
            else:
                overlap = max((iou(r.box, b) for b in gt_boxes.values()), default=0.0)
                kind = "duplicate" if overlap >= IOU_MIN else "elsewhere"
                false[kind][0] += 1
                false[kind][1] += r.status == "ok"
                false_conf.append(r.det_conf)
                tag = f"{kind}_{'ok' if r.status == 'ok' else 'review'}_{r.det_conf:.2f}_{Path(source).stem[:30]}"
                photo.crop(tuple(round(v) for v in r.box)).save(crops_dir / f"{tag}_{len(false_conf)}.jpg")
                rows.append(dict(image=Path(source).name, box="", gt="", raw=r.raw, plate=r.plate or "",
                                 status=r.status, outcome=f"false_{kind}", ocr_conf=round(r.ocr_conf, 3),
                                 det_conf=round(r.det_conf, 3), iou=round(overlap, 3)))
        for key in free:
            if labels[key]["status"] == "ok":
                outcome[key] = "missed"
                rows.append(dict(image=key[0], box=key[1], gt=labels[key]["plate"], raw="", plate="",
                                 status="", outcome="missed", ocr_conf="", det_conf="", iou=""))

    n = readable
    count = {k: sum(v == k for v in outcome.values()) for k in ("correct", "wrong", "review", "missed")}
    m = {
        "plates": n,
        **{k: v / n for k, v in count.items()},
        "false_detections": sum(v[0] for v in false.values()),
        "false_detections_ok": sum(v[1] for v in false.values()),
        "false_duplicates": false["duplicate"][0],
        "false_elsewhere": false["elsewhere"][0],
        "photos": len(by_photo),
        "ms_photo_median": statistics.median(ms_photo),
        "ms_detection_median": statistics.median(ms_det),
    }
    run_ts = datetime.now().isoformat(timespec="seconds")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "test_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "model_name", "metric", "value", "dataset_split", "run_ts"])
        for k, v in m.items():
            w.writerow(["e2e", "yolo26n+plateocr", k, round(v, 4), "test", run_ts])
    with open(dataset.ROOT / "ocr" / "data" / "e2e_predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\nreadable plates          {n}")
    for k in ("correct", "wrong", "review", "missed"):
        print(f"  {k:22} {count[k]:4}  {count[k] / n:6.1%}")
    for kind in ("duplicate", "elsewhere"):
        print(f"false detections, {kind:10} {false[kind][0]:4}  (passed as a valid plate: {false[kind][1]})")
    if false_conf:
        q = statistics.quantiles(false_conf, n=4) if len(false_conf) > 1 else [false_conf[0]] * 3
        print(f"  their YOLO confidence: quartiles {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f}, "
              f">= 0.5: {sum(c >= 0.5 for c in false_conf)}")
        print(f"  crops: {crops_dir}/")
    print(f"ms per photo, median     {m['ms_photo_median']:.1f}  (YOLO {m['ms_detection_median']:.1f})")
    print(f"status ok needs confidence >= {MIN_CONF}")
    print(f"\nsaved {OUT / 'test_metrics.csv'}")


if __name__ == "__main__":
    main()
