"""Photo -> plates: YOLO26n finds the plates, fast-plate-ocr reads them, the plate rules check them.

    from pipeline import PlateReader
    reader = PlateReader()
    for r in reader.read("photo.jpg"):
        print(r.plate, r.status)

Each plate found gets a status:
    ok       valid Turkish plate read with confidence >= MIN_CONF: safe to open / close a record
    review   no valid plate, or a low-confidence one: goes to the manual review queue
YOLO runs on the whole photo (it scales it to 640 px itself) and returns boxes in the photo's
own pixels, so the plate is cropped from the full-resolution photo, as in the OCR tests.
"""
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

import dataset
from engines import MAX_FIXES, MIN_CONF, make
from plate_rules import correct

WEIGHTS = dataset.ROOT / "detection" / "weights" / "best_yolo26n.pt"


@dataclass
class Reading:
    box: tuple          # (x1, y1, x2, y2) in the photo's pixels
    det_conf: float     # YOLO's confidence that this is a plate
    raw: str            # OCR output
    plate: str | None   # valid plate after the rules, or None
    ocr_conf: float     # OCR confidence (weakest character)
    status: str         # "ok" or "review"
    ms_ocr: float


class PlateReader:
    def __init__(self, weights=WEIGHTS, det_conf=0.25, device=None):
        from ultralytics import YOLO
        self.detector = YOLO(str(weights))
        self.det_conf, self.device = det_conf, device
        self.ocr, self.pad = make("plateocr")
        self.last_ms_det = 0.0

    def read(self, photo):
        """photo: path or PIL image -> [Reading], most confident detection first."""
        if not isinstance(photo, Image.Image):
            photo = dataset.open_rgb(Path(photo))
        photo = photo.convert("RGB")
        t = time.perf_counter()
        result = self.detector.predict(photo, imgsz=640, conf=self.det_conf, device=self.device, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        self.last_ms_det = (time.perf_counter() - t) * 1000

        W, H = photo.size
        readings = []
        for (x1, y1, x2, y2), c in sorted(zip(boxes, confs), key=lambda bc: -bc[1]):
            xywh = ((x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H)
            crop = photo.crop(dataset.pixel_box(xywh, photo.size, self.pad))
            r = self.ocr.read(crop)
            plate, _ = correct(r.text, MAX_FIXES)
            status = "ok" if plate is not None and r.conf >= MIN_CONF else "review"
            readings.append(Reading((float(x1), float(y1), float(x2), float(y2)), float(c),
                                    r.text, plate, r.conf, status, r.ms))
        return readings
