#!/usr/bin/env python3
"""Occupancy data for the forecast: read from MySQL, clean, put on a regular half-hour grid.

The rules were fixed after looking at the data and before any model was run
(docs/sunum-notlari.md, section 9):

1. Only car parks with data both before and after the test start take part; a car park
   without training data cannot be fitted, one without test data cannot be scored.
2. Times are rounded to the nearest half hour; only the 18 slots 08:00 ... 16:30 are kept
   (the few 07:3x readings fall outside).
3. If two readings land in the same slot, the one closer to the slot time is kept.
4. Values above capacity and zeros stay; nothing is filled in.

The grid has every car park x every day from the first to the last date x 18 slots, with
NaN where nothing was measured (whole days included). Keeping the empty cells means that
18 steps back is always "the same slot yesterday" and 126 steps back "the same slot last
week", which the models rely on.

    python forecast/prepare.py      # prints what each rule removed and the grid summary
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "database"))
from connection import engine                                         # noqa: E402

FIRST_SLOT, LAST_SLOT, STEP = 8 * 60, 16 * 60 + 30, 30              # minutes after midnight
SLOTS_PER_DAY = (LAST_SLOT - FIRST_SLOT) // STEP + 1                  # 18
VAL_START = pd.Timestamp("2016-11-22")                                # validation: last 2 weeks before test
TEST_START = pd.Timestamp("2016-12-06")                               # test: last 2 weeks of the data


def load_raw():
    sql = "SELECT otopark_kodu, kapasite, doluluk, zaman FROM doluluk_verisi"
    return pd.read_sql(sql, engine())


def clean(raw):
    """Apply rules 1-3. Returns the kept readings and a list of (step, rows left) for the report."""
    report = [("rows in doluluk_verisi", len(raw))]
    df = raw.copy()

    # 1. car parks that have both training and test data
    first = df.groupby("otopark_kodu")["zaman"].min()
    last = df.groupby("otopark_kodu")["zaman"].max()
    keep = first[(first < TEST_START) & (last >= TEST_START)].index
    dropped = sorted(set(df["otopark_kodu"]) - set(keep))
    df = df[df["otopark_kodu"].isin(keep)]
    report.append((f"car parks without training or test data dropped {dropped}", len(df)))

    # 2. nearest half hour, 08:00 ... 16:30 only
    minutes = df["zaman"].dt.hour * 60 + df["zaman"].dt.minute + df["zaman"].dt.second / 60
    slot_min = ((minutes + STEP / 2) // STEP * STEP).astype(int)    # halves round up
    df = df.assign(tarih=df["zaman"].dt.normalize(), slot_min=slot_min,
                   uzaklik=(minutes - slot_min).abs())
    df = df[(df["slot_min"] >= FIRST_SLOT) & (df["slot_min"] <= LAST_SLOT)]
    report.append(("outside 08:00-16:30 after rounding dropped", len(df)))

    # 3. one reading per slot: the closest to the slot time
    df = (df.sort_values(["otopark_kodu", "tarih", "slot_min", "uzaklik"])
            .drop_duplicates(["otopark_kodu", "tarih", "slot_min"], keep="first"))
    report.append(("second reading in the same slot dropped", len(df)))

    df = df.assign(dilim=(df["slot_min"] - FIRST_SLOT) // STEP,
                   oran=df["doluluk"] / df["kapasite"])
    return df[["otopark_kodu", "kapasite", "tarih", "dilim", "doluluk", "oran"]], report


def to_grid(df):
    """Every car park x every day x every slot; doluluk and oran NaN where not measured."""
    days = pd.date_range(df["tarih"].min(), df["tarih"].max(), freq="D")
    parks = sorted(df["otopark_kodu"].unique())
    full = pd.MultiIndex.from_product([parks, days, range(SLOTS_PER_DAY)],
                                      names=["otopark_kodu", "tarih", "dilim"])
    grid = df.set_index(["otopark_kodu", "tarih", "dilim"])[["doluluk", "oran"]].reindex(full).reset_index()
    grid["kapasite"] = grid["otopark_kodu"].map(df.groupby("otopark_kodu")["kapasite"].first())
    grid["zaman"] = grid["tarih"] + pd.to_timedelta(FIRST_SLOT + grid["dilim"] * STEP, unit="min")
    grid["donem"] = np.select([grid["tarih"] >= TEST_START, grid["tarih"] >= VAL_START],
                              ["test", "val"], default="train")
    return grid[["otopark_kodu", "kapasite", "zaman", "tarih", "dilim", "donem", "doluluk", "oran"]]


def load_grid():
    """What the models use: the cleaned readings on the full grid."""
    df, _ = clean(load_raw())
    return to_grid(df)


def main():
    raw = load_raw()
    df, report = clean(raw)
    print("Cleaning")
    for step, rows in report:
        print(f"  {rows:6}  {step}")

    grid = to_grid(df)
    n_parks, n_days = grid["otopark_kodu"].nunique(), grid["tarih"].nunique()
    print(f"\nGrid: {n_parks} car parks x {n_days} days x {SLOTS_PER_DAY} slots = {len(grid)} cells, "
          f"{grid['oran'].notna().sum()} measured ({grid['oran'].notna().mean():.1%})")

    print("\nPeriods")
    for donem in ("train", "val", "test"):
        part = grid[grid["donem"] == donem]
        print(f"  {donem:5}  {part['tarih'].min():%Y-%m-%d} - {part['tarih'].max():%Y-%m-%d}  "
              f"{part['tarih'].nunique():2} days, {part['oran'].notna().sum():5} measured cells "
              f"({part['oran'].notna().mean():.1%})")

    rate = grid["oran"]
    print(f"\nOccupancy rate: mean {rate.mean():.1%}, min {rate.min():.1%}, max {rate.max():.1%}, "
          f"above capacity {(rate > 1).sum()}, zero {(rate == 0).sum()}")
    print("\nMean rate by slot (all car parks, all days):")
    by_slot = grid.groupby("dilim")["oran"].mean()
    print("  " + "  ".join(f"{(FIRST_SLOT + d * STEP) // 60:02d}:{(FIRST_SLOT + d * STEP) % 60:02d} {r:.0%}"
                           for d, r in by_slot.items()))


if __name__ == "__main__":
    main()
