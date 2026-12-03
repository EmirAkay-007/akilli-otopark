#!/usr/bin/env python3
"""Load the measured results into the model_metrikleri table.

Reads every results/**/test_metrics.csv:
    long layout  (task, model_name, metric, value, dataset_split, run_ts): OCR and end-to-end
    wide layout  (model, subset, precision, recall, ...): detection; one row per model and
                 subset becomes one row per metric, the subset added to the metric name
                 (mAP50_95 for all test images, mAP50_95_trplaka for one source)
The detection file has no run time, so the file's modification time stands in for it.
Running it again updates the same rows instead of adding copies (unique key on task, model,
metric, split and run time).

    python database/import_metrics.py
"""
import csv
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from connection import ROOT, connect                                  # noqa: E402

UPSERT = """INSERT INTO model_metrikleri (gorev, model_adi, metrik, deger, veri_bolumu, calisma_zamani)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE deger = VALUES(deger)"""


def rows_from(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        data = list(reader)
    if "task" in fields:
        return [(r["task"], r["model_name"], r["metric"], float(r["value"]), r["dataset_split"],
                 datetime.fromisoformat(r["run_ts"])) for r in data]
    if {"model", "subset"} <= set(fields):
        run_ts = datetime.fromtimestamp(path.stat().st_mtime).replace(microsecond=0)
        out = []
        for r in data:
            for key, value in r.items():
                if key in ("model", "subset") or value in ("", None):
                    continue
                metric = key if r["subset"] == "all" else f"{key}_{r['subset']}"
                out.append(("detection", r["model"], metric, float(value), "test", run_ts))
        return out
    print(f"  skipped {path.relative_to(ROOT)}: unknown layout")
    return []


def main():
    files = sorted((ROOT / "results").glob("**/test_metrics.csv"))
    conn = connect()
    cur = conn.cursor()
    total = 0
    for path in files:
        rows = rows_from(path)
        cur.executemany(UPSERT, rows)
        total += len(rows)
        print(f"  {path.relative_to(ROOT)}: {len(rows)} rows")
    conn.commit()
    cur.execute("SELECT gorev, COUNT(*) FROM model_metrikleri GROUP BY gorev ORDER BY gorev")
    print(f"\n{total} rows written; in the table now:", ", ".join(f"{g} {n}" for g, n in cur.fetchall()))

    print("\nExample query: each task's models on their main test metric")
    cur.execute("""
        SELECT gorev, model_adi, metrik, ROUND(deger, 3)
        FROM model_metrikleri
        WHERE veri_bolumu = 'test'
          AND (gorev, metrik) IN (('detection', 'mAP50_95'), ('detection', 'recall'),
                                  ('ocr', 'exact_rules'), ('ocr', 'ms_median'), ('e2e', 'correct'))
        ORDER BY gorev, metrik, deger DESC""")
    for row in cur.fetchall():
        print("  {:10} {:18} {:12} {}".format(*row))
    conn.close()


if __name__ == "__main__":
    main()
