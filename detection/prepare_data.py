#!/usr/bin/env python3
"""Merge the Roboflow plate datasets in detection/data/raw into one YOLO dataset.

Each folder in detection/data/raw/ is one Roboflow YOLO export (data.yaml plus
train/valid/test folders). For every source the script:

- keeps only the plate class and renumbers it to 0 ("plate"); other classes are dropped
- turns polygon labels into boxes
- keeps the source's own train / valid / test split, so augmented copies of a
  training photo never reach evaluation. When a source has no test split, or one too
  small to measure anything (under 50 images or a quarter of valid), its valid and
  test photos are pooled and halved; a source with only train gives 10% to val and 10% to test.
  Photos are moved as groups: Roboflow names variants of one photo <original>.rf.<hash>
- drops val / test images that look the same as a training image (difference hash),
  so a photo published in two datasets cannot be scored as unseen
- shrinks photos whose longer side is above --max-side (default 640, the training
  size). YOLO would shrink them to that size anyway; doing it once here keeps the
  training cache small and the epochs fast. The full-size originals stay in raw/

Output: detection/data/plates/{train,val,test}/{images,labels}, its data.yaml,
results/dataset_summary.csv and, with --preview, results/dataset_preview.jpg.

    python detection/prepare_data.py --preview 9
"""
import argparse
import csv
import os
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "detection" / "data" / "raw"
OUT = ROOT / "detection" / "data" / "plates"
RESULTS = ROOT / "results"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PLATE_NAME = re.compile(r"plat|plaka|licen[cs]e", re.IGNORECASE)
SPLIT_DIRS = {"train": "train", "valid": "val", "val": "val", "test": "test"}


def class_names(data):
    names = data.get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return [str(n) for n in names]


def plate_class_ids(names):
    ids = {i for i, n in enumerate(names) if PLATE_NAME.search(n)}
    if not ids and len(names) == 1:
        ids = {0}
    return ids


def group_of(stem):
    return stem.split(".rf.")[0]


def read_boxes(label_path, keep):
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5 or int(float(parts[0])) not in keep:
            continue
        v = [float(p) for p in parts[1:]]
        if len(v) == 4:
            x, y, w, h = v
            x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
        else:
            xs, ys = v[0::2], v[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
        if x2 - x1 > 0 and y2 - y1 > 0:
            boxes.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    return boxes


def dhash(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def split_groups(items, parts, rng):
    """Divide items into len(parts) lists by photo group, in the given proportions."""
    groups = defaultdict(list)
    for it in items:
        groups[it["group"]].append(it)
    keys = sorted(groups)
    rng.shuffle(keys)
    out, start = [], 0
    for i, share in enumerate(parts):
        end = len(keys) if i == len(parts) - 1 else start + round(share * len(keys))
        out.append([it for k in keys[start:end] for it in groups[k]])
        start = end
    return out


def load_source(src, rng):
    data = yaml.safe_load((src / "data.yaml").read_text())
    names = class_names(data)
    keep = plate_class_ids(names)
    if not keep:
        print(f"  ! {src.name}: no plate class in {names}, skipped")
        return []
    print(f"  {src.name}: classes {names} -> keeping {[names[i] for i in sorted(keep)]} as 'plate'")

    found = defaultdict(list)
    for folder, split in SPLIT_DIRS.items():
        img_dir = src / folder / "images"
        if not img_dir.is_dir():
            continue
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMAGE_TYPES:
                continue
            found[split].append({
                "source": src.name,
                "image": img,
                "group": group_of(img.stem),
                "boxes": read_boxes(src / folder / "labels" / (img.stem + ".txt"), keep),
            })

    if found["val"] and len(found["test"]) < max(50, len(found["val"]) // 4):
        before = (len(found["val"]), len(found["test"]))
        found["val"], found["test"] = split_groups(found["val"] + found["test"], [0.5, 0.5], rng)
        print(f"    valid/test {before[0]}/{before[1]} is too thin for testing:"
              f" pooled and halved to {len(found['val'])}/{len(found['test'])}")
    elif not found["test"] and not found["val"]:
        found["train"], found["val"], found["test"] = split_groups(found["train"], [0.8, 0.1, 0.1], rng)
        print(f"    train only: 10% to val, 10% to test")

    seen = {}
    for split in ("train", "val", "test"):
        for it in found[split]:
            it["split"] = split
            if seen.setdefault(it["group"], split) != split:
                print(f"    ! photo group {it['group']} appears in {seen[it['group']]} and {split}")
    return [it for split in ("train", "val", "test") for it in found[split]]


def drop_duplicates(items, max_bits):
    print(f"  hashing {len(items)} images ...")
    for it in items:
        it["hash"] = dhash(it["image"])
    train = np.array([it["hash"] for it in items if it["split"] == "train"], dtype=np.uint64)
    kept_eval = np.zeros(0, dtype=np.uint64)
    kept, dropped = [], defaultdict(int)
    for it in items:
        if it["split"] == "train":
            kept.append(it)
            continue
        h = np.uint64(it["hash"])
        near_train = train.size and np.bitwise_count(train ^ h).min() <= max_bits
        near_eval = kept_eval.size and np.bitwise_count(kept_eval ^ h).min() <= max_bits
        if near_train or near_eval:
            dropped[(it["source"], it["split"])] += 1
            continue
        kept.append(it)
        kept_eval = np.append(kept_eval, h)
    return kept, dropped


def write_dataset(items, max_side):
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        (OUT / split / "images").mkdir(parents=True)
        (OUT / split / "labels").mkdir(parents=True)
    resized = 0
    for it in items:
        name = f"{it['source']}__{it['image'].name}"
        dst = OUT / it["split"] / "images" / name
        with Image.open(it["image"]) as im:
            if max_side and max(im.size) > max_side:
                im = im.convert("RGB")
                im.thumbnail((max_side, max_side), Image.LANCZOS)
                im.save(dst.with_suffix(".jpg"), quality=95)
                resized += 1
                dst = None
        if dst is not None:
            try:
                os.link(it["image"], dst)
            except OSError:
                shutil.copy2(it["image"], dst)
        lines = [f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for x, y, w, h in it["boxes"]]
        (OUT / it["split"] / "labels" / (Path(name).stem + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""))
    print(f"  {resized} images shrunk to {max_side} px on the longer side" if max_side else "  images kept at full size")
    (OUT / "data.yaml").write_text(yaml.safe_dump({
        "path": str(OUT),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {0: "plate"},
    }, sort_keys=False))


def write_summary(items, dropped):
    rows = []
    for (source, split) in sorted({(it["source"], it["split"]) for it in items} | set(dropped)):
        sel = [it for it in items if it["source"] == source and it["split"] == split]
        rows.append({
            "source": source,
            "split": split,
            "images": len(sel),
            "boxes": sum(len(it["boxes"]) for it in sel),
            "background_images": sum(1 for it in sel if not it["boxes"]),
            "dropped_duplicates": dropped.get((source, split), 0),
        })
    for split in ("train", "val", "test"):
        sel = [r for r in rows if r["split"] == split]
        rows.append({"source": "TOTAL", "split": split,
                     **{k: sum(r[k] for r in sel) for k in ("images", "boxes", "background_images", "dropped_duplicates")}})
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "dataset_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n  {'source':<14}{'split':<7}{'images':>8}{'boxes':>8}{'no plate':>10}{'dropped':>9}")
    for r in rows:
        print(f"  {r['source']:<14}{r['split']:<7}{r['images']:>8}{r['boxes']:>8}"
              f"{r['background_images']:>10}{r['dropped_duplicates']:>9}")


def write_preview(items, count, rng):
    pool = [it for it in items if it["split"] == "val" and it["boxes"]]
    picks = rng.sample(pool, min(count, len(pool)))
    if not picks:
        return
    cols = int(np.ceil(np.sqrt(len(picks))))
    rows = int(np.ceil(len(picks) / cols))
    tile = 320
    sheet = Image.new("RGB", (cols * tile, rows * tile), "white")
    for i, it in enumerate(picks):
        with Image.open(it["image"]) as im:
            im = im.convert("RGB")
            draw = ImageDraw.Draw(im)
            W, H = im.size
            for x, y, w, h in it["boxes"]:
                draw.rectangle([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H],
                               outline=(255, 40, 40), width=max(2, W // 200))
            im.thumbnail((tile, tile))
            sheet.paste(im, ((i % cols) * tile, (i // cols) * tile))
    sheet.save(RESULTS / "dataset_preview.jpg", quality=90)
    print(f"\n  preview: {RESULTS / 'dataset_preview.jpg'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sources", nargs="*", help="folders in detection/data/raw (default: all)")
    ap.add_argument("--max-bits", type=int, default=3, help="hash distance treated as the same photo")
    ap.add_argument("--max-side", type=int, default=640,
                    help="shrink photos whose longer side is above this (0 keeps full size)")
    ap.add_argument("--preview", type=int, default=0, help="save this many labelled val images to results/")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    sources = [RAW / s for s in args.sources] if args.sources else sorted(
        p for p in RAW.iterdir() if (p / "data.yaml").exists())
    if not sources:
        raise SystemExit(f"no Roboflow exports with a data.yaml found in {RAW}")

    print("Reading sources")
    items = [it for src in sources for it in load_source(src, rng)]
    print("Removing val/test images already seen in train")
    items, dropped = drop_duplicates(items, args.max_bits)
    print(f"Writing {OUT}")
    write_dataset(items, args.max_side)
    write_summary(items, dropped)
    if args.preview:
        write_preview(items, args.preview, rng)
    print(f"\n  data.yaml: {OUT / 'data.yaml'}")


if __name__ == "__main__":
    main()
