"""XGBoost: one model for all car parks, on a table made from the time series.

Each row is one car park's slot on one day; the target is its occupancy rate. The features use
only what is known the evening before: the calendar, and measurements of yesterday and of the
same day last week. Nothing from the forecast day itself, so every row is a fair day-ahead
forecast and a single fitted model can score whole periods at once.

Missing measurements stay missing (NaN): XGBoost learns at each split which side missing
values should go to.
"""
import numpy as np
import pandas as pd
import xgboost

FEATURES = ["dilim", "haftanin_gunu", "dun_ayni_dilim", "gecen_hafta_ayni_dilim",
            "dun_ortalamasi", "kapasite"]

# The settings tried, fixed before any was scored, from the simplest to the most complex.
# The lowest validation MAE wins; ties go to the earlier (simpler) one.
GRID = [{"max_depth": d, "n_estimators": n, "learning_rate": lr}
        for d in (3, 5, 7) for n in (200, 500) for lr in (0.05, 0.1)]
SEED = 0


def name(params):
    return f"XGBoost(depth={params['max_depth']}, trees={params['n_estimators']}, lr={params['learning_rate']})"


def add_features(grid):
    """Feature columns for every cell of the grid (full grid: every car park has every day)."""
    wide = grid.pivot_table(index=["otopark_kodu", "tarih"], columns="dilim", values="oran", dropna=False)
    by_park = wide.groupby(level="otopark_kodu")
    yesterday, last_week = by_park.shift(1), by_park.shift(7)
    per_day = pd.DataFrame({"dun_ortalamasi": yesterday.mean(axis=1)})       # NaN if no reading yesterday
    out = grid.join(yesterday.stack(future_stack=True).rename("dun_ayni_dilim"),
                    on=["otopark_kodu", "tarih", "dilim"])
    out = out.join(last_week.stack(future_stack=True).rename("gecen_hafta_ayni_dilim"),
                   on=["otopark_kodu", "tarih", "dilim"])
    out = out.join(per_day, on=["otopark_kodu", "tarih"])
    out["haftanin_gunu"] = out["tarih"].dt.day_of_week
    return out


def fit(train_rows, params):
    model = xgboost.XGBRegressor(objective="reg:squarederror", random_state=SEED, n_jobs=1, **params)
    return model.fit(train_rows[FEATURES], train_rows["oran"])


def predict(model, rows):
    return np.clip(model.predict(rows[FEATURES]), 0, None)
