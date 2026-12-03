"""The two OCR engines behind one interface: read(plate crop) -> OCRResult(text, conf, ms).

Preprocessing (preprocess(), same options for both engines):
    grey        colour -> grey
    height      scale so each text line is this many px tall (None: keep the size)
    deskew      rotate so the text lines are level (plates are often photographed
                at an angle; the box around a tilted plate is also much taller)
    contrast    None, "clahe" (local contrast: evens out shadow, glare, dirt)
                or "otsu" (black and white at the threshold that splits the histogram best)
After reading, text clearly smaller than the plate characters is dropped (min_height):
dealer names on the frame, the "TR" of the blue band.
Both engines are limited to the characters a Turkish plate can contain (plate_rules.ALLOWED).

EasyOCR: a neural text detector (CRAFT) finds the words, a CRNN reads each one. GPU.
    detector=False skips the detector and reads the whole crop as one line (two
    lines for a squarer crop).
Tesseract: the classic open-source engine (LSTM recogniser since version 4). CPU only.
    psm 7: one line (a squarer crop gets 6), 6: a block of lines, 11: sparse text.
    pytesseract starts a new tesseract process for every call; that start-up is part
    of its ms/plate.
fast-plate-ocr ("plateocr"): small models trained only on licence plates (65+ countries,
    Turkey included), with one output slot per character. They take the whole plate
    crop and squeeze it to a fixed input size themselves, so only the deskew option
    applies. Run with ONNX Runtime on the CPU: the models are tiny, and the GPU build of
    ONNX Runtime needs its own matching CUDA libraries.
Pieces of text are put back in reading order: top line first, each line left to right.

ms is the engine call only; preprocessing is not included.
"""
import time
from dataclasses import dataclass

import cv2
import numpy as np

from plate_rules import ALLOWED

HEIGHT = 96            # px per text line after scaling
TWO_LINE_RATIO = 2.0   # width / height below this: treat as a two-line plate
_readers = {}          # EasyOCR / fast-plate-ocr models, loaded once per process


@dataclass
class OCRResult:
    text: str      # raw engine output, lines joined, spaces removed
    conf: float    # engine's own confidence, 0-1 (mean over the pieces read)
    ms: float


def is_two_line(img):
    return img.shape[1] / img.shape[0] < TWO_LINE_RATIO


def deskew_angle(grey, max_angle=20, step=1):
    """Rotation (degrees) that makes the text lines horizontal.

    Projection profile: the dark strokes are summed row by row; when the lines are
    level, rows alternate between full (characters) and empty (gaps), so the row
    sums vary the most. Works for one- and two-line plates alike.
    """
    small = cv2.resize(grey, (max(1, round(grey.shape[1] * 48 / grey.shape[0])), 48), interpolation=cv2.INTER_AREA)
    bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    h, w = bw.shape
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + step / 2, step):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1.0)
        rows = cv2.warpAffine(bw, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0).sum(axis=1, dtype=np.float64)
        score = float(rows.var())
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def rotate(img, angle):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def preprocess(crop, grey=True, height=HEIGHT, contrast="clahe", deskew=False):
    """PIL image or RGB array -> uint8 array (grey, or RGB when grey=False)."""
    img = np.asarray(crop.convert("RGB")) if hasattr(crop, "convert") else np.asarray(crop)
    if grey:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if height:
        h, w = img.shape[:2]
        lines = 2 if is_two_line(img) else 1       # same character height for two-line plates
        scale = height * lines / h
        interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        img = cv2.resize(img, (max(1, round(w * scale)), height * lines), interpolation=interp)
    if deskew:
        angle = deskew_angle(img if grey else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
        if angle:
            img = rotate(img, angle)
    if contrast and not grey:
        raise ValueError("contrast needs grey=True")
    if contrast == "clahe":
        img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 8)).apply(img)
    elif contrast == "otsu":
        img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    elif contrast:
        raise ValueError(f"unknown contrast {contrast!r}")
    return img


def _piece_height(box):
    """Height of a (possibly tilted) quadrilateral: mean length of its left and right edges."""
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = box
    return (np.hypot(x3 - x0, y3 - y0) + np.hypot(x2 - x1, y2 - y1)) / 2


def main_text(pieces, min_height=0.6):
    """Drop text clearly smaller than the plate's characters.

    Dealer names and web addresses on the plate frame, the "TR" of the blue band and
    screws are all smaller than the registration characters; without this they are
    read and glued onto the plate.
    """
    if not pieces or not min_height:
        return pieces
    tallest = max(_piece_height(b) for b, _, _ in pieces)
    return [p for p in pieces if _piece_height(p[0]) >= min_height * tallest]


def _reading_order(pieces):
    """[(box, text, conf)] -> pieces sorted into lines (top first), each line left to right."""
    items = []
    for box, text, conf in pieces:
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        items.append(((min(ys) + max(ys)) / 2, max(ys) - min(ys), min(xs), text, conf))
    items.sort(key=lambda it: it[0])
    lines = []
    for it in items:
        if lines and abs(it[0] - lines[-1][-1][0]) < 0.5 * max(it[1], lines[-1][-1][1]):
            lines[-1].append(it)
        else:
            lines.append([it])
    return [it for line in lines for it in sorted(line, key=lambda it: it[2])]


class EasyOCREngine:
    name = "easyocr"

    def __init__(self, gpu=True, detector=True, min_height=0.6, **prep):
        import easyocr
        if gpu not in _readers:
            _readers[gpu] = easyocr.Reader(["en"], gpu=gpu, verbose=False)
        self.reader, self.detector, self.min_height, self.prep = _readers[gpu], detector, min_height, prep

    def read(self, crop):
        img = preprocess(crop, **self.prep)
        t = time.perf_counter()
        if self.detector:
            pieces = self.reader.readtext(img, allowlist=ALLOWED, detail=1, paragraph=False)
        else:
            h, w = img.shape[:2]
            boxes = [[0, w, 0, h // 2], [0, w, h // 2, h]] if is_two_line(img) else [[0, w, 0, h]]
            pieces = self.reader.recognize(img, horizontal_list=boxes, free_list=[],
                                           allowlist=ALLOWED, detail=1, paragraph=False)
        ms = (time.perf_counter() - t) * 1000
        return _result(main_text(pieces, self.min_height), ms)


def _result(pieces, ms):
    ordered = _reading_order(pieces)
    text = "".join(it[3] for it in ordered).replace(" ", "")
    conf = float(np.mean([it[4] for it in ordered])) if ordered else 0.0
    return OCRResult(text, conf, ms)


class TesseractEngine:
    name = "tesseract"

    def __init__(self, psm=7, min_height=0.6, **prep):
        """psm 7: one line (6 is used for a two-line crop); 6: a block of lines; 11: sparse text."""
        import pytesseract
        self.tess, self.psm, self.min_height, self.prep = pytesseract, psm, min_height, prep

    def read(self, crop):
        img = preprocess(crop, **self.prep)
        psm = 6 if self.psm == 7 and is_two_line(img) else self.psm
        img = cv2.copyMakeBorder(img, 16, 16, 16, 16, cv2.BORDER_REPLICATE)   # Tesseract wants a margin
        # the space in the whitelist matters: without it Tesseract 5 glues the words together
        # and reports confidence 0 for them
        config = f'--oem 1 --psm {psm} -c "tessedit_char_whitelist={ALLOWED} "'
        t = time.perf_counter()
        d = self.tess.image_to_data(img, lang="eng", config=config, output_type=self.tess.Output.DICT)
        ms = (time.perf_counter() - t) * 1000
        pieces = []
        for text, conf, x, y, w, h in zip(d["text"], d["conf"], d["left"], d["top"], d["width"], d["height"]):
            if text.strip() and float(conf) >= 0:
                pieces.append(([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], text, float(conf) / 100))
        return _result(main_text(pieces, self.min_height), ms)


class PlateOCREngine:
    name = "plateocr"

    def __init__(self, model="cct-s-v2-global-model", deskew=False, **_):
        from fast_plate_ocr import LicensePlateRecognizer
        if model not in _readers:
            _readers[model] = LicensePlateRecognizer(model, device="cpu")
        self.reader, self.deskew = _readers[model], deskew
        self.rgb = self.reader.config.image_color_mode == "rgb"

    def read(self, crop):
        img = preprocess(crop, grey=not self.rgb, height=None, contrast=None, deskew=self.deskew)
        t = time.perf_counter()
        pred = self.reader.run_one(img, return_confidence=True)
        ms = (time.perf_counter() - t) * 1000
        probs = pred.char_probs[: len(pred.plate)] if pred.char_probs is not None else []
        conf = float(np.min(probs)) if len(probs) else 0.0    # weakest character: one wrong letter is a wrong plate
        return OCRResult(pred.plate, conf, ms)


ENGINES = {"easyocr": EasyOCREngine, "tesseract": TesseractEngine, "plateocr": PlateOCREngine}

# Chosen on the val plates with ocr/tune_ocr.py (results/ocr/tune_val.csv, 3 Dec 2026):
# the best setting of each engine by plates read correctly, then fewer wrong plates.
CHOSEN = {
    "easyocr": dict(pad=0.05, detector=True, grey=True, height=96, contrast=None, deskew=True, min_height=0.6),
    "tesseract": dict(pad=0.05, psm=6, grey=True, height=96, contrast=None, deskew=True, min_height=0.6),
    "plateocr": dict(pad=0.15, model="cct-s-v2-global-model", deskew=True),
}
MAX_FIXES = 1    # 2 fixes added wrong plates on val without adding right ones
MIN_CONF = 0.7   # below this the plate goes to manual review (val: plateocr wrong 4.9 % -> 2.5 %)


def make(name):
    """(engine, crop pad) with the chosen settings."""
    settings = dict(CHOSEN[name])
    pad = settings.pop("pad")
    return ENGINES[name](**settings), pad
