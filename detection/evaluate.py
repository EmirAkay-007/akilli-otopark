#!/usr/bin/env python3
"""Score the trained plate detectors on the held-out test split.

For every model it reports precision, recall, F1, mAP50 and mAP50-95 on the whole
test split and on each source dataset separately, plus the time for one image at
a time (the way the gate camera will use it), on the GPU and on the CPU, split into
preprocess / inference / postprocess. Results go to results/detection/test_metrics.csv.

    python detection/evaluate.py --models yolo26n yolo11n
"""
import argparse
import csv
import statistics
from pathlib import Path

import yaml
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "detection" / "data" / "plates"
WEIGHTS = ROOT / "detection" / "weights"
OUT = ROOT / "results" / "detection" / "test_metrics.csv"


def test_subsets():
    """data.yaml files for the whole test split and for each source in it."""
    images = sorted(p for p in (DATA / "test" / "images").iterdir() if p.is_file())
    subsets = {"all": images}
    for img in images:
        subsets.setdefault(img.name.split("__")[0], []).append(img)
    out = {}
    for name, files in subsets.items():
        listing = DATA / f"test_{name}.txt"
        listing.write_text("\n".join(str(f) for f in files) + "\n")
        cfg = DATA / f"test_{name}.yaml"
        cfg.write_text(yaml.safe_dump({"path": str(DATA), "train": "train/images", "val": str(listing),
                                       "test": str(listing), "names": {0: "plate"}}, sort_keys=False))
        out[name] = (cfg, files)
    return out


def single_image_ms(model, files, device, count=100):
    """Median preprocess / inference / postprocess time when images arrive one by one."""
    files = files[:count]
    for f in files[:10]:
        model.predict(str(f), imgsz=640, device=device, verbose=False)
    runs = [model.predict(str(f), imgsz=640, device=device, verbose=False)[0].speed for f in files]
    return {k: statistics.median(r[k] for r in runs) for k in ("preprocess", "inference", "postprocess")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=["yolo26n", "yolo11n"])
    ap.add_argument("--device", default="0", help="device for scoring and the GPU timing")
    ap.add_argument("--cpu-images", type=int, default=50, help="images timed on the CPU")
    args = ap.parse_args()

    subsets = test_subsets()
    rows = []
    for name in args.models:
        weights = WEIGHTS / f"best_{name}.pt"
        if not weights.exists():
            print(f"! {weights} not found, skipped")
            continue
        model = YOLO(str(weights))
        model.fuse()
        params = sum(p.numel() for p in model.model.parameters())
        gflops = get_flops(model.model, 640)
        gpu = single_image_ms(model, subsets["all"][1], args.device)
        cpu = single_image_ms(YOLO(str(weights)), subsets["all"][1], "cpu", args.cpu_images)
        for subset, (cfg, files) in subsets.items():
            m = model.val(data=str(cfg), split="test", imgsz=640, batch=16, device=args.device,
                          plots=False, verbose=False, project=str(ROOT / "runs"),
                          name=f"test_{name}_{subset}", exist_ok=True)
            p, r = float(m.box.mp), float(m.box.mr)
            rows.append({
                "model": name,
                "subset": subset,
                "images": len(files),
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
                "mAP50": round(float(m.box.map50), 4),
                "mAP50_95": round(float(m.box.map), 4),
                **{f"{dev}_{k}_ms": (round(v, 2) if subset == "all" else "")
                   for dev, speed in (("gpu", gpu), ("cpu", cpu))
                   for k, v in (*speed.items(), ("total", sum(speed.values())))},
                "params_M": round(params / 1e6, 2),
                "GFLOPs": round(gflops, 1),
            })

    if not rows:
        raise SystemExit("no trained models found in detection/weights")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'model':<9}{'subset':<13}{'images':>7}{'P':>8}{'R':>8}{'F1':>8}{'mAP50':>8}{'mAP50-95':>10}")
    for r in rows:
        print(f"{r['model']:<9}{r['subset']:<13}{r['images']:>7}{r['precision']:>8}{r['recall']:>8}{r['f1']:>8}"
              f"{r['mAP50']:>8}{r['mAP50_95']:>10}")
    print(f"\nms per image, one at a time  {'pre':>7}{'infer':>8}{'post':>7}{'total':>8}")
    for r in rows:
        if r["subset"] == "all":
            for dev in ("gpu", "cpu"):
                print(f"{r['model']:<9}{dev:<20}{r[f'{dev}_preprocess_ms']:>7}{r[f'{dev}_inference_ms']:>8}"
                      f"{r[f'{dev}_postprocess_ms']:>7}{r[f'{dev}_total_ms']:>8}")
    print(f"\n{'model':<9}{'params (M)':>11}{'GFLOPs':>8}")
    for r in rows:
        if r["subset"] == "all":
            print(f"{r['model']:<9}{r['params_M']:>11}{r['GFLOPs']:>8}")
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
