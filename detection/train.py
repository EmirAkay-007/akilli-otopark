#!/usr/bin/env python3
"""Train one YOLO plate detector on the merged dataset.

Both models are trained with the same data, image size, epochs, batch and seed,
so their results can be compared directly:

    python detection/train.py --model yolo26n
    python detection/train.py --model yolo11n

After training, the best weights are copied to detection/weights/best_<model>.pt
and the training curves and plots to results/detection/<model>/.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "detection" / "data" / "plates" / "data.yaml"
WEIGHTS = ROOT / "detection" / "weights"
RESULTS = ROOT / "results" / "detection"
KEEP = ["results.csv", "results.png", "args.yaml", "confusion_matrix.png",
        "BoxPR_curve.png", "BoxF1_curve.png"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="yolo26n or yolo11n (any Ultralytics detection model)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20, help="stop if val mAP has not improved for this many epochs")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default="disk", choices=["ram", "disk", "none"],
                    help="store resized images (disk: .npy files, deterministic; ram: faster but not deterministic)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    if not DATA.exists():
        raise SystemExit(f"{DATA} not found; run detection/prepare_data.py first")

    model = YOLO(f"{args.model}.pt")
    model.train(
        data=str(DATA),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        cache=False if args.cache == "none" else args.cache,
        seed=args.seed,
        deterministic=True,
        device=args.device,
        project=str(ROOT / "runs"),
        name=args.model,
        plots=True,
    )

    run = Path(model.trainer.save_dir)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    best = WEIGHTS / f"best_{args.model}.pt"
    shutil.copy2(run / "weights" / "best.pt", best)

    out = RESULTS / args.model
    out.mkdir(parents=True, exist_ok=True)
    for name in KEEP:
        if (run / name).exists():
            shutil.copy2(run / name, out / name)

    print(f"\nrun folder : {run}")
    print(f"best model : {best}")
    print(f"kept plots : {out}")


if __name__ == "__main__":
    main()
