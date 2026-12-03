#!/usr/bin/env python3
"""Choose the OCR settings on the val plates, so the test plates stay unseen.

Every engine setting below is run on every readable val plate (ocr/data/gt_val.csv),
cropped from the full-resolution photo with two margins. For each setting:
    raw       engine output is already the plate (letters and digits only)
    correct   plate_rules.correct() gives the right plate
    wrong     it gives a valid but different plate (would open the wrong record)
    review    it gives up (None): goes to the manual review queue
The best setting of each engine is then run through the two safety knobs:
max_fixes of the plate rules and a minimum engine confidence.

    python ocr/tune_ocr.py

Output: results/ocr/tune_val.csv (scores only) and, with the plate texts,
ocr/data/tune_val_predictions.csv (git-ignored). Tesseract runs on several CPU
threads at once here, so no timings are reported; ocr/evaluate_ocr.py measures them.
"""
import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")   # one thread per tesseract process when running several

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset                                                        # noqa: E402
from engines import ENGINES                                           # noqa: E402
from plate_rules import clean, correct                                # noqa: E402

PADS = (0.0, 0.05, 0.15)
ENGINE_PADS = {"easyocr": (0.05, 0.15), "tesseract": (0.05, 0.15), "plateocr": PADS}   # plateocr wants a tight crop
PREPS = {
    "crop": dict(),                     # plateocr: the model scales the crop itself
    "grey96": dict(grey=True, height=96, contrast=None),
    "grey96+clahe": dict(grey=True, height=96, contrast="clahe"),
    "grey96+otsu": dict(grey=True, height=96, contrast="otsu"),
}
# first round (3 Dec): no-detector EasyOCR and Tesseract psm 13 were far behind; colour,
# unscaled and 64 px inputs never beat grey96. Kept out of this round.
MODES = {
    "easyocr": {"detector": dict(detector=True)},
    "tesseract": {"psm6": dict(psm=6), "psm7": dict(psm=7), "psm11": dict(psm=11)},
    "plateocr": {"cct-s-v2": dict(model="cct-s-v2-global-model"),
                 "mobilevit-v2": dict(model="global-plates-mobile-vit-v2-model")},
}
ENGINE_PREPS = {"easyocr": ("grey96", "grey96+clahe"), "tesseract": ("grey96", "grey96+clahe", "grey96+otsu"),
                "plateocr": ("crop",)}
DESKEW = (False, True)
MIN_HEIGHT = (0.0, 0.6)    # 0: keep all text; 0.6: drop text under 60 % of the tallest
ENGINE_MIN_HEIGHT = {"easyocr": MIN_HEIGHT, "tesseract": MIN_HEIGHT, "plateocr": (0.0,)}   # one output, nothing to drop
CONF_STEPS = (0.0, 0.3, 0.5, 0.7, 0.9)
OUT = dataset.ROOT / "results" / "ocr"


def score(rows, max_fixes=2, min_conf=0.0):
    n = len(rows)
    correct_n = wrong = 0
    for r in rows:
        plate, _ = correct(r["raw"], max_fixes)
        if plate is None or r["conf"] < min_conf:
            continue
        correct_n += plate == r["gt"]
        wrong += plate != r["gt"]
    return dict(n=n, raw=sum(clean(r["raw"]) == r["gt"] for r in rows) / n,
                correct=correct_n / n, wrong=wrong / n, review=(n - correct_n - wrong) / n)


def main():
    gt_path = dataset.ROOT / "ocr" / "data" / "gt_val.csv"
    with open(gt_path, newline="") as f:
        gt = {(r["image"], int(r["box"])): r["plate"] for r in csv.DictReader(f) if r["status"] == "ok"}
    plates = [p for p in dataset.plates("val") if p.key in gt]
    print(f"{len(plates)} readable val plates; cropping ...")
    crops, photo, path = {}, None, None
    for p in plates:
        if p.source != path:
            path, photo = p.source, dataset.open_rgb(p.source)
        for pad in PADS:
            crops[(p.key, pad)] = dataset.crop(p, pad=pad, photo=photo)

    engines = ENGINES
    results, predictions = [], []
    settings = [(e, f"{mode} {prep}{' deskew' if dk else ''} h{mh} pad{pad}", pad,
                 dict(**margs, **PREPS[prep], deskew=dk, min_height=mh))
                for e, modes in MODES.items() for mode, margs in modes.items()
                for prep in ENGINE_PREPS[e] for dk in DESKEW for mh in ENGINE_MIN_HEIGHT[e] for pad in ENGINE_PADS[e]]
    print(f"{len(settings)} settings")
    for i, (engine_name, setting, pad, kwargs) in enumerate(settings, 1):
        eng = engines[engine_name](**kwargs)
        jobs = [crops[(p.key, pad)] for p in plates]
        if engine_name == "tesseract":
            with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
                outs = list(pool.map(eng.read, jobs))
        else:
            outs = [eng.read(c) for c in jobs]
        rows = [dict(gt=gt[p.key], raw=o.text, conf=o.conf) for p, o in zip(plates, outs)]
        s = score(rows)
        results.append(dict(engine=engine_name, setting=setting, rows=rows, **s))
        predictions += [dict(engine=engine_name, setting=setting, image=p.key[0], box=p.key[1],
                             gt=r["gt"], raw=r["raw"], conf=round(r["conf"], 3))
                        for p, r in zip(plates, rows)]
        print(f"  [{i:2}/{len(settings)}] {engine_name:10}{setting:40} correct {s['correct']:6.1%}"
              f"  wrong {s['wrong']:6.1%}", flush=True)

    for engine_name in MODES:
        top = sorted((r for r in results if r["engine"] == engine_name),
                     key=lambda r: (r["correct"], -r["wrong"]), reverse=True)[:8]
        print(f"\n{engine_name}: top settings")
        for r in top:
            print(f"  {r['setting']:40} raw {r['raw']:6.1%}  correct {r['correct']:6.1%}"
                  f"  wrong {r['wrong']:6.1%}  review {r['review']:6.1%}")

    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["engine", "setting", "n", "raw", "correct", "wrong", "review"]
    with open(OUT / "tune_val.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys + ["max_fixes", "min_conf"])
        for r in results:
            w.writerow([r[k] if k in ("engine", "setting", "n") else f"{r[k]:.4f}" for k in keys] + [2, 0.0])
        best = {}
        for engine_name in MODES:
            best[engine_name] = max((r for r in results if r["engine"] == engine_name),
                                    key=lambda r: (r["correct"], -r["wrong"]))
            for max_fixes in (0, 1, 2):
                for min_conf in CONF_STEPS:
                    s = score(best[engine_name]["rows"], max_fixes, min_conf)
                    w.writerow([engine_name, best[engine_name]["setting"], s["n"]]
                               + [f"{s[k]:.4f}" for k in keys[3:]] + [max_fixes, min_conf])
    with open(dataset.ROOT / "ocr" / "data" / "tune_val_predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(predictions[0]))
        w.writeheader()
        w.writerows(predictions)

    for engine_name, b in best.items():
        print(f"\n{engine_name} best: {b['setting']}  (correct {b['correct']:.1%}, wrong {b['wrong']:.1%})")
        print(f"  {'max_fixes':>9}  " + "".join(f"{'conf>=' + str(c):>22}" for c in CONF_STEPS))
        for max_fixes in (0, 1, 2):
            cells = []
            for min_conf in CONF_STEPS:
                s = score(b["rows"], max_fixes, min_conf)
                cells.append(f"{s['correct']:5.1%} /{s['wrong']:5.1%} /{s['review']:5.1%}")
            print(f"  {max_fixes:>9}  " + "".join(f"{c:>22}" for c in cells))
        print("  cells: correct / wrong / review")
    print(f"\nsaved {OUT / 'tune_val.csv'}")


if __name__ == "__main__":
    main()
