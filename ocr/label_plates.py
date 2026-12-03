#!/usr/bin/env python3
"""Type the text of every plate in a split, to score the OCR engines against.

Each plate is shown cropped from the full-resolution photo and enlarged, with the
whole photo below it and the plate marked in red. The answers go to
ocr/data/gt_<split>.csv after every plate, so Esc can stop the work at any point and
the next run starts at the first plate without an answer.

The text is typed from scratch, never pre-filled by an OCR engine: a person tends
to accept a suggestion, which would favour the engine that made it.

    python ocr/label_plates.py              # test split, trplaka photos
    python ocr/label_plates.py --split val

Keys
    type the plate, Enter   saved, on to the next plate without an answer;
                            spaces, lower case and Turkish ı / i / İ are fine
    x, Enter                plate cannot be read (left out of the OCR scores)
    Enter twice             keep a text that does not fit the Turkish plate format
    Backspace on empty box  back to the previous plate (its answer is shown for editing)
    Esc                     quit
"""
import argparse
import csv
import os
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageDraw, ImageTk

import dataset
from plate_rules import is_valid, pretty

FIELDS = ["image", "box", "plate", "status"]
CROP_BOX = (900, 220)       # enlarged plate fits in this (px)
CONTEXT_BOX = (900, 380)    # whole photo fits in this
TURKISH_I = str.maketrans({"i": "I", "ı": "I", "İ": "I"})


def normalise(text):
    """What the user typed -> plate text: upper case, letters and digits only."""
    return "".join(ch for ch in text.translate(TURKISH_I).upper() if ch.isalnum())


def fit(size, box):
    s = min(box[0] / size[0], box[1] / size[1])
    return max(1, round(size[0] * s)), max(1, round(size[1] * s))


def load(path):
    answers = {}
    if path.exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                answers[(row["image"], int(row["box"]))] = (row["plate"], row["status"])
    return answers


def save(path, answers, items):
    order = {it.key: i for i, it in enumerate(items)}
    keys = sorted(answers, key=lambda k: (order.get(k, len(order)), k))
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for k in keys:
            w.writerow([k[0], k[1], *answers[k]])
    os.replace(tmp, path)   # a crash mid-write never leaves a half-written file


class Labeler:
    def __init__(self, root, items, out):
        self.root, self.items, self.out = root, items, out
        self.answers = load(out)
        self.pending = None             # text waiting for a second Enter
        self.photo_path = self.photo = None
        self.i = self.next_open(0)

        root.title("Plaka etiketleme")
        self.info = tk.Label(root, font=("DejaVu Sans", 12), anchor="w")
        self.info.pack(fill="x", padx=10, pady=(8, 2))
        # blank images keep both panes at a fixed pixel size (a Label without an image counts in characters)
        self.blank_crop = tk.PhotoImage(width=CROP_BOX[0], height=CROP_BOX[1])
        self.blank_context = tk.PhotoImage(width=CONTEXT_BOX[0], height=CONTEXT_BOX[1])
        self.crop_view = tk.Label(root, bg="#202020", image=self.blank_crop)
        self.crop_view.pack(padx=10, pady=4)
        self.context_view = tk.Label(root, bg="#202020", image=self.blank_context, compound="center",
                                     fg="white", font=("DejaVu Sans", 16))
        self.context_view.pack(padx=10, pady=4)
        self.entry = tk.Entry(root, font=("DejaVu Sans Mono", 26), width=16, justify="center")
        self.entry.pack(pady=(6, 2))
        self.status = tk.Label(root, font=("DejaVu Sans", 13))
        self.status.pack()
        tk.Label(root, font=("DejaVu Sans", 10), fg="#666",
                 text="Enter: kaydet   x + Enter: okunamaz   biçim dışıysa Enter iki kez   "
                      "boşken Backspace: geri   Esc: çık").pack(pady=(2, 8))

        self.entry.bind("<Return>", self.on_enter)
        self.entry.bind("<KP_Enter>", self.on_enter)
        self.entry.bind("<BackSpace>", self.on_backspace)
        self.entry.bind("<KeyRelease>", self.on_change)
        root.bind("<Escape>", lambda e: root.destroy())
        self.show()
        root.after(200, self.entry.focus_force)

    def next_open(self, start):
        """First plate without an answer from start on, wrapping round; len(items) when none is left."""
        n = len(self.items)
        return next((j % n for j in range(start, start + n) if self.items[j % n].key not in self.answers), n)

    # --- drawing -------------------------------------------------------------
    def counts(self):
        keys = {it.key for it in self.items}
        done = [v for k, v in self.answers.items() if k in keys]
        unreadable = sum(1 for _, s in done if s == "unreadable")
        return len(done), unreadable

    def show(self):
        done, unreadable = self.counts()
        self.pending = None
        self.entry.delete(0, "end")
        if self.i >= len(self.items):
            self.crop_view.config(image=self.blank_crop)
            self.context_view.config(image=self.blank_context, text="Bitti. Düzeltmek için boşken Backspace.")
            self.info.config(text=f"{done} / {len(self.items)} plaka yanıtlandı, {unreadable} okunamaz")
            self.status.config(text=f"Kayıt: {self.out}", fg="#2a7")
            return
        it = self.items[self.i]
        if it.source != self.photo_path:
            self.photo_path, self.photo = it.source, dataset.open_rgb(it.source)

        plate = dataset.crop(it, pad=0.15, photo=self.photo)
        self.crop_img = ImageTk.PhotoImage(plate.resize(fit(plate.size, CROP_BOX), Image.Resampling.LANCZOS))
        self.crop_view.config(image=self.crop_img, width=CROP_BOX[0], height=CROP_BOX[1])

        ctx = self.photo.copy()
        ctx.thumbnail(CONTEXT_BOX)
        draw = ImageDraw.Draw(ctx)
        for k, b in enumerate(it.all_boxes):
            if k != it.box:
                draw.rectangle(dataset.pixel_box(b, ctx.size, 0.1), outline=(170, 170, 170), width=1)
        draw.rectangle(dataset.pixel_box(it.xywh, ctx.size, 0.1), outline=(255, 40, 40), width=3)
        self.context_img = ImageTk.PhotoImage(ctx)
        self.context_view.config(image=self.context_img, text="", width=CONTEXT_BOX[0], height=CONTEXT_BOX[1])

        left, _, right, _ = dataset.pixel_box(it.xywh, self.photo.size)
        width_px = right - left
        self.info.config(text=f"{self.i + 1} / {len(self.items)}   ·   yanıtlanan {done}, okunamaz {unreadable}"
                              f"   ·   {it.source.name[:40]}   ·   plaka {it.box + 1}/{len(it.all_boxes)}"
                              f"   ·   {width_px} px")
        old = self.answers.get(it.key)
        if old:
            self.entry.insert(0, "x" if old[1] == "unreadable" else old[0])
            self.entry.icursor("end")
            self.entry.select_range(0, "end")
            self.status.config(text="Kayıtlı yanıt; değiştirmek için yaz, aynen geçmek için Enter.", fg="#555")
        else:
            self.status.config(text="", fg="black")

    # --- keys ----------------------------------------------------------------
    def on_change(self, event=None):
        if event is not None and event.keysym in ("Return", "KP_Enter", "BackSpace", "Escape"):
            return
        text = normalise(self.entry.get())
        if self.pending is not None and text != self.pending:
            self.pending = None
        if not text:
            self.status.config(text="")
        elif text == "X":
            self.status.config(text="okunamaz olarak kaydedilecek", fg="#a60")
        elif is_valid(text):
            self.status.config(text=f"{pretty(text)}   ✓", fg="#2a7")
        else:
            self.status.config(text=f"{text}   Türk plaka biçimine uymuyor", fg="#c33")

    def on_enter(self, event=None):
        if self.i >= len(self.items):
            return "break"
        text = normalise(self.entry.get())
        if not text:
            self.status.config(text="Boş. Okunamıyorsa x yazıp Enter.", fg="#a60")
            return "break"
        if text == "X":
            answer = ("", "unreadable")
        elif is_valid(text) or self.pending == text:
            answer = (text, "ok")
        else:
            self.pending = text
            self.status.config(text=f"{text} biçime uymuyor. Doğruysa tekrar Enter, değilse düzelt.", fg="#c33")
            return "break"
        self.answers[self.items[self.i].key] = answer
        save(self.out, self.answers, self.items)
        self.i = self.next_open(self.i + 1)
        self.show()
        return "break"

    def on_backspace(self, event=None):
        if self.entry.get() == "" and self.i > 0:
            self.i -= 1
            self.show()
            return "break"
        self.root.after(1, self.on_change)
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--source", default="trplaka", help="dataset folder in detection/data/raw")
    ap.add_argument("--out", type=Path, help="default: ocr/data/gt_<split>.csv")
    args = ap.parse_args()

    items = dataset.plates(args.split, args.source)
    if not items:
        raise SystemExit(f"no {args.source} plates in the {args.split} split")
    out = args.out or dataset.ROOT / "ocr" / "data" / f"gt_{args.split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(items)} plates in {len(dict.fromkeys(it.image for it in items))} photos -> {out}")

    root = tk.Tk()
    app = Labeler(root, items, out)
    root.mainloop()
    done, unreadable = app.counts()
    print(f"answered {done} / {len(items)} ({unreadable} unreadable), saved to {out}")


if __name__ == "__main__":
    main()
