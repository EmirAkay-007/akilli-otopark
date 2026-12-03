#!/usr/bin/env python3
"""Load the UCI Parking Birmingham measurements into the doluluk_verisi table, as they are.

Every row of the CSV goes in unchanged: occupancy above capacity, negative values and the
early 07:3x readings included. Cleaning belongs to the forecasting code, so the database keeps
the raw data and the cleaning rules stay visible in one place.

The table has a unique key on (otopark_kodu, zaman). Rows already there, and rows the file
repeats with the same car park and time, are skipped, so the script can be run again safely.
Anything else that goes wrong (a value that does not fit a column) stops the script instead of
being turned into a warning, which INSERT IGNORE would do.

    python database/import_birmingham.py [forecast/data/dataset.csv]

Data: Stolfi, D. (2017). Parking Birmingham. UCI Machine Learning Repository, CC BY 4.0.
https://doi.org/10.24432/C51K5Z
"""
import csv
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from connection import ROOT, connect                                  # noqa: E402

DEFAULT_CSV = ROOT / "forecast" / "data" / "dataset.csv"
COLUMNS = ["SystemCodeNumber", "Capacity", "Occupancy", "LastUpdated"]
BATCH = 1000

# The no-op update makes a repeated (otopark_kodu, zaman) a skip rather than an error,
# without hiding other errors the way INSERT IGNORE does.
INSERT = """INSERT INTO doluluk_verisi (otopark_kodu, kapasite, doluluk, zaman)
            VALUES (%s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE otopark_kodu = otopark_kodu"""


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header != COLUMNS:
            raise SystemExit(f"unexpected header in {path}: {header}, expected {COLUMNS}")
        rows = []
        for line_no, rec in enumerate(reader, start=2):
            try:
                rows.append((rec[0], int(rec[1]), int(rec[2]),
                             datetime.strptime(rec[3], "%Y-%m-%d %H:%M:%S")))
            except (ValueError, IndexError) as e:
                raise SystemExit(f"{path}, line {line_no}: {rec} ({e})")
    return rows


def count(cur):
    cur.execute("SELECT COUNT(*) FROM doluluk_verisi")
    return cur.fetchone()[0]


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    if not path.exists():
        raise SystemExit(f"{path} not found: download it first (README, 'Occupancy data')")
    rows = read_rows(path)
    unique = len({(r[0], r[3]) for r in rows})
    print(f"{path.name}: {len(rows)} rows, {unique} unique (car park, time), "
          f"{len(rows) - unique} repeated in the file")

    conn = connect()
    cur = conn.cursor()
    before = count(cur)
    for i in range(0, len(rows), BATCH):
        cur.executemany(INSERT, rows[i:i + BATCH])
    conn.commit()
    after = count(cur)
    print(f"doluluk_verisi: {before} rows before, {after - before} added, "
          f"{len(rows) - (after - before)} skipped, {after} now")

    print("\nExample query: car parks with the highest mean occupancy rate")
    cur.execute("""
        SELECT otopark_kodu, kapasite, COUNT(*) AS olcum,
               DATE(MIN(zaman)), DATE(MAX(zaman)),
               ROUND(100 * AVG(doluluk / kapasite), 1) AS ort_doluluk_yuzde
        FROM doluluk_verisi
        GROUP BY otopark_kodu, kapasite
        ORDER BY ort_doluluk_yuzde DESC
        LIMIT 5""")
    for row in cur.fetchall():
        print("  {:18} {:5} {:5} {} {} {:>6}%".format(*row))

    print("\nExample query: mean occupancy rate of all car parks by hour of day")
    cur.execute("""
        SELECT HOUR(zaman) AS saat, COUNT(*) AS olcum,
               ROUND(100 * AVG(doluluk / kapasite), 1) AS ort_doluluk_yuzde
        FROM doluluk_verisi
        GROUP BY saat
        ORDER BY saat""")
    for row in cur.fetchall():
        print("  {:02d}:00  {:5}  {:>5}%".format(*row))
    conn.close()


if __name__ == "__main__":
    main()
