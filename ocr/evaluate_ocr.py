#!/usr/bin/env python3
"""Score the three OCR engines on the test plates, once, with the settings chosen on val.

The test plates were never used to choose anything. Each readable plate (ocr/data/gt_test.csv)
is cropped from the full-resolution photo with its labelled box and read by every engine
(settings: engines.CHOSEN). Reported for each engine:

    before / after the plate rules (the 2x2 of the plan, per engine)
        exact    the text is the plate, letters and digits only
        CER      character error rate: edits needed to turn the output into the plate,
                 divided by the plate's length (after the rules: the corrected plate, or the
                 cleaned text when the rules gave up)
    with the rules, every plate accepted        correct / wrong / review
    system operating point (confidence >= MIN_CONF)  correct / wrong / review
    exact plates by plate width in the photo (px)
    ms per plate: engine call only, one plate at a time after a warm-up; EasyOCR on the
                  GPU, Tesseract and fast-plate-ocr on the CPU

    python ocr/evaluate_ocr.py

Output: results/ocr/test_metrics.csv in the model_metrics table layout
(task, model_name, metric, value, dataset_split, run_ts) and, with the plate texts,
ocr/data/test_predictions.csv (git-ignored).
"""
import csv
import statistics
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset                                                         # noqa: E402
from engines import MAX_FIXES, MIN_CONF, make                          # noqa: E402
from plate_rules import clean, correct                                 # noqa: E402

ENGINE_NAMES = ("easyocr", "tesseract", "plateocr")
WIDTH_BINS = ((0, 100), (100, 150), (150, 250), (250, 10**6))
OUT = dataset.ROOT / "results" / "ocr"


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def bin_name(lo, hi):
    return f"{lo}-{hi}px" if hi < 10**6 else f"{lo}px+"


def main():
    with open(dataset.ROOT / "ocr" / "data" / "gt_test.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    gt = {(r["image"], int(r["box"])): r["plate"] for r in rows if r["status"] == "ok"}
    unreadable = sum(r["status"] == "unreadable" for r in rows)
    plates = [p for p in dataset.plates("test") if p.key in gt]
    print(f"{len(plates)} readable test plates ({unreadable} unreadable, left out)")

    photos, widths = {}, {}
    for p in plates:
        if p.source not in photos:
            photos = {p.source: dataset.open_rgb(p.source)}          # keep one photo in memory
        photo = photos[p.source]
        left, _, right, _ = dataset.pixel_box(p.xywh, photo.size)
        widths[p.key] = right - left
    run_ts = datetime.now().isoformat(timespec="seconds")

    metrics, predictions, summary = [], [], {}
    for name in ENGINE_NAMES:
        engine, pad = make(name)
        crops = {}
        for p in plates:                                              # crop first: only the engine is timed
            if p.source not in photos:
                photos = {p.source: dataset.open_rgb(p.source)}
            crops[p.key] = dataset.crop(p, pad=pad, photo=photos[p.source])
        engine.read(crops[plates[0].key])                             # warm-up
        out = []
        for p in plates:
            r = engine.read(crops[p.key])
            fixed, fixes = correct(r.text, MAX_FIXES)
            out.append(dict(key=p.key, gt=gt[p.key], raw=r.text, clean=clean(r.text), fixed=fixed,
                            conf=r.conf, ms=r.ms, width=widths[p.key]))
        n = len(out)
        accepted = [o for o in out if o["fixed"] is not None]
        sure = [o for o in accepted if o["conf"] >= MIN_CONF]
        m = {
            "plates": n,
            "exact_raw": sum(o["clean"] == o["gt"] for o in out) / n,
            "exact_rules": sum(o["fixed"] == o["gt"] for o in out) / n,
            "cer_raw": sum(edit_distance(o["clean"], o["gt"]) for o in out) / sum(len(o["gt"]) for o in out),
            "cer_rules": sum(edit_distance(o["fixed"] or o["clean"], o["gt"]) for o in out)
                         / sum(len(o["gt"]) for o in out),
            "wrong_rules": sum(o["fixed"] != o["gt"] for o in accepted) / n,
            "review_rules": (n - len(accepted)) / n,
            "correct_at_conf": sum(o["fixed"] == o["gt"] for o in sure) / n,
            "wrong_at_conf": sum(o["fixed"] != o["gt"] for o in sure) / n,
            "review_at_conf": (n - len(sure)) / n,
            "ms_median": statistics.median(o["ms"] for o in out),
            "ms_mean": statistics.fmean(o["ms"] for o in out),
        }
        for lo, hi in WIDTH_BINS:
            sel = [o for o in out if lo <= o["width"] < hi]
            m[f"plates_{bin_name(lo, hi)}"] = len(sel)
            m[f"exact_rules_{bin_name(lo, hi)}"] = sum(o["fixed"] == o["gt"] for o in sel) / len(sel) if sel else 0.0
        summary[name] = m
        metrics += [dict(task="ocr", model_name=name, metric=k, value=round(v, 4), dataset_split="test", run_ts=run_ts)
                    for k, v in m.items()]
        predictions += [dict(engine=name, image=o["key"][0], box=o["key"][1], gt=o["gt"], raw=o["raw"],
                             fixed=o["fixed"] or "", conf=round(o["conf"], 3), ms=round(o["ms"], 2),
                             width_px=o["width"]) for o in out]
        print(f"  {name} done", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "test_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0]))
        w.writeheader()
        w.writerows(metrics)
    with open(dataset.ROOT / "ocr" / "data" / "test_predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(predictions[0]))
        w.writeheader()
        w.writerows(predictions)

    s = summary
    print(f"\n{'':24}" + "".join(f"{n:>12}" for n in ENGINE_NAMES))
    for label, key, fmt in [
        ("exact, before rules", "exact_raw", "{:.1%}"), ("exact, after rules", "exact_rules", "{:.1%}"),
        ("CER, before rules", "cer_raw", "{:.3f}"), ("CER, after rules", "cer_rules", "{:.3f}"),
        ("wrong plate (all kept)", "wrong_rules", "{:.1%}"), ("review (all kept)", "review_rules", "{:.1%}"),
        (f"correct, conf>={MIN_CONF}", "correct_at_conf", "{:.1%}"), (f"wrong, conf>={MIN_CONF}", "wrong_at_conf", "{:.1%}"),
        (f"review, conf>={MIN_CONF}", "review_at_conf", "{:.1%}"),
        ("ms/plate median", "ms_median", "{:.1f}"), ("ms/plate mean", "ms_mean", "{:.1f}"),
    ] + [(f"exact {bin_name(lo, hi)} (n={s['plateocr'][f'plates_{bin_name(lo, hi)}']})",
          f"exact_rules_{bin_name(lo, hi)}", "{:.1%}") for lo, hi in WIDTH_BINS]:
        print(f"{label:24}" + "".join(f"{fmt.format(s[n][key]):>12}" for n in ENGINE_NAMES))
    print(f"\nsaved {OUT / 'test_metrics.csv'}")


if __name__ == "__main__":
    main()
