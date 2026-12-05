#!/usr/bin/env python3
"""Measure the review-queue noise filter of the app on the val photos.

app/app.py treats a box as noise when YOLO's confidence is below 0.4 and the OCR gave no
valid plate: it is neither saved nor put in the review queue. On the test photos such boxes
made most of the 70 needless reviews (docs/sunum-notlari.md, section 8). The question here is
the price: how many real, readable plates does the filter throw away? A plate that is
thrown away is not seen by anyone, while in the queue a person would have fixed it.

Decision rule, fixed before running: the threshold stays at 0.4 if the filter drops at most
1 % of the readable val plates; otherwise it is lowered. 0.3 and 0.5 are printed for context.

Same matching as ocr/evaluate_e2e.py: every box YOLO26n finds on a val photo is matched to a
labelled plate (IoU >= 0.3, most confident box first) and sorted into
    readable    on a plate a person could read (ocr/data/gt_val.csv, status ok)
    unreadable  on a plate labelled unreadable
    duplicate   a second box on a plate that already has one
    elsewhere   no labelled plate there (background, plate fragment, grille ...)

    python ocr/evaluate_noise_filter.py

Output: printed table and results/e2e/noise_filter_val.csv (counts only, no plate texts).
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset                                                         # noqa: E402
from evaluate_e2e import IOU_MIN, iou                                  # noqa: E402
from pipeline import PlateReader                                       # noqa: E402

THRESHOLDS = (0.3, 0.4, 0.5)
CHOSEN = 0.4
MAX_LOST = 0.01           # share of readable plates the filter may drop
OUT = dataset.ROOT / "results" / "e2e" / "noise_filter_val.csv"
GROUPS = ("readable", "unreadable", "duplicate", "elsewhere")


def is_noise(r, threshold):
    return r.det_conf < threshold and r.plate is None


def main():
    with open(dataset.ROOT / "ocr" / "data" / "gt_val.csv", newline="") as f:
        labels = {(r["image"], int(r["box"])): r for r in csv.DictReader(f)}
    by_photo = defaultdict(list)
    for p in dataset.plates("val"):
        if p.key in labels:
            by_photo[p.source].append(p)
    readable = sum(labels[p.key]["status"] == "ok" for ps in by_photo.values() for p in ps)
    print(f"{len(by_photo)} val photos, {readable} readable plates")

    reader = PlateReader()
    boxes = []                       # (group, reading) for every box YOLO found
    missed = 0                       # readable plates with no box at all (not the filter's doing)
    for source, plates in by_photo.items():
        photo = dataset.open_rgb(source)
        gt = {p.key: dataset.pixel_box(p.xywh, photo.size) for p in plates}
        free = set(gt)
        for r in reader.read(photo):                                 # most confident box first
            best = max(free, key=lambda k: iou(r.box, gt[k]), default=None)
            if best is not None and iou(r.box, gt[best]) >= IOU_MIN:
                free.discard(best)
                group = "readable" if labels[best]["status"] == "ok" else "unreadable"
            else:
                overlap = max((iou(r.box, b) for b in gt.values()), default=0.0)
                group = "duplicate" if overlap >= IOU_MIN else "elsewhere"
            boxes.append((group, r))
        missed += sum(labels[k]["status"] == "ok" for k in free)

    review = sum(r.status == "review" for _, r in boxes)
    total = {g: sum(grp == g for grp, _ in boxes) for g in GROUPS}
    print(f"{len(boxes)} boxes: " + ", ".join(f"{total[g]} {g}" for g in GROUPS))
    print(f"readable plates YOLO found no box on: {missed} (not affected by the filter)")
    print(f"review boxes without the filter: {review}\n")

    print(f"{'threshold':>9} {'dropped':>8}  " + "  ".join(f"{g:>10}" for g in GROUPS) + f"  {'queue left':>10}")
    rows = []
    for t in THRESHOLDS:
        dropped = {g: sum(grp == g and is_noise(r, t) for grp, r in boxes) for g in GROUPS}
        n_dropped = sum(dropped.values())
        print(f"{t:>9} {n_dropped:>8}  " + "  ".join(f"{dropped[g]:>10}" for g in GROUPS)
              + f"  {review - n_dropped:>10}")
        rows.append(dict(threshold=t, boxes=len(boxes), review_boxes=review, dropped=n_dropped,
                         **{f"dropped_{g}": dropped[g] for g in GROUPS},
                         readable_plates=readable, readable_dropped_share=round(dropped["readable"] / readable, 4)))

    chosen = next(r for r in rows if r["threshold"] == CHOSEN)
    share = chosen["readable_dropped_share"]
    verdict = "keep" if share <= MAX_LOST else "lower the threshold"
    print(f"\nat {CHOSEN}: {chosen['dropped_readable']} of {readable} readable plates dropped ({share:.1%}); "
          f"limit {MAX_LOST:.0%} -> {verdict}")
    print(f"queue load: {review} -> {chosen['review_boxes'] - chosen['dropped']} review boxes "
          f"on {len(by_photo)} photos")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {OUT.relative_to(dataset.ROOT)}")


if __name__ == "__main__":
    main()
