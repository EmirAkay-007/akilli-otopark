"""Plates of the merged detection dataset, cropped from their full-resolution photos.

detection/data/plates/ holds photos shrunk to 640 px for YOLO training; a plate there
is 4-6 times smaller than in the original. OCR needs every pixel, so the boxes are
read from the merged labels (normalised, so they fit any resolution) and applied to
the original photo in detection/data/raw/<source>/.

Only image files are listed: Ultralytics writes its disk cache (*.npy) next to the
images, so a plain glob would count every cached photo twice.
"""
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "detection" / "data" / "raw"
MERGED = ROOT / "detection" / "data" / "plates"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Plate:
    image: str          # file name in the merged dataset, e.g. trplaka__IMG_1_JPG.rf.abc.jpg
    box: int            # line of this plate in the image's label file, from 0
    source: Path        # full-resolution original in raw/
    xywh: tuple         # normalised YOLO box (centre x, centre y, width, height)
    all_boxes: tuple    # every plate box of the same image

    @property
    def key(self):
        return self.image, self.box


def plates(split="test", source="trplaka"):
    """Every labelled plate of one source in one split, ordered by image and box."""
    raw = {}
    for folder in ("train", "valid", "test"):
        d = RAW / source / folder / "images"
        if d.is_dir():
            raw.update({p.stem: p for p in d.iterdir() if p.suffix.lower() in IMAGE_TYPES})
    prefix = f"{source}__"
    out = []
    for im in sorted((MERGED / split / "images").glob(prefix + "*")):
        if im.suffix.lower() not in IMAGE_TYPES:
            continue
        src = raw.get(im.stem.removeprefix(prefix))
        if src is None:
            raise FileNotFoundError(f"no original for {im.name} in {RAW / source}")
        label = MERGED / split / "labels" / f"{im.stem}.txt"
        boxes = tuple(tuple(float(v) for v in line.split()[1:5])
                      for line in label.read_text().splitlines() if line.strip())
        out.extend(Plate(im.name, k, src, b, boxes) for k, b in enumerate(boxes))
    return out


def pixel_box(xywh, size, pad=0.0):
    """Normalised box -> pixel (left, top, right, bottom), grown by pad x its own size, clipped."""
    x, y, w, h = xywh
    W, H = size
    bw, bh = w * W, h * H
    left, right = x * W - bw / 2 - pad * bw, x * W + bw / 2 + pad * bw
    top, bottom = y * H - bh / 2 - pad * bh, y * H + bh / 2 + pad * bh
    return (max(0, round(left)), max(0, round(top)), min(W, round(right)), min(H, round(bottom)))


def open_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def crop(plate, pad=0.0, photo=None):
    """The plate from its full-resolution photo. Pass photo to reuse an image already opened."""
    photo = photo if photo is not None else open_rgb(plate.source)
    return photo.crop(pixel_box(plate.xywh, photo.size, pad))
