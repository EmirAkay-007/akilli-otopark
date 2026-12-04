#!/usr/bin/env python3
"""Day-ahead occupancy forecast: every half-hour slot of tomorrow, from the data up to today.

Models are compared on the same cells: every measured slot of the period being scored.
Settings are chosen on the validation weeks; the test weeks are scored once at the end.

1. Validation: the SARIMA candidates and the XGBoost settings are fitted on 4 Oct - 21 Nov and
   scored on 22 Nov - 5 Dec next to the naive baseline; the lowest MAE wins (results/forecast/
   val_search.csv).
2. Test: the chosen settings are refitted on 4 Oct - 5 Dec and 6 - 19 Dec is scored once.
3. Metrics (val and test) go to model_metrikleri and results/forecast/test_metrics.csv; the test
   forecasts, in vehicles, to doluluk_tahminleri; figures to results/forecast/.

Forecasts below zero are set to zero for every model (a car park cannot be less than empty).

    python forecast/train_forecast.py
"""
import csv
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

# One math-library thread per process, set before numpy is loaded (here and in every worker,
# which re-imports this file). Many fits run side by side in processes; on top of that, a
# multi-threaded sum adds numbers in a varying order, which nudged the fitted SARIMA
# parameters and made two runs give slightly different errors.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np                                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sarima                                                          # noqa: E402
import xgb                                                             # noqa: E402
from prepare import SLOTS_PER_DAY, TEST_START, VAL_START, load_grid    # noqa: E402
from connection import connect                                         # noqa: E402  (prepare adds database/)

RESULTS = Path(__file__).resolve().parents[1] / "results" / "forecast"
MODELS = ("naive", "sarima", "xgboost")     # column names here, model_adi in the database

LOOKBACK_DAYS = 7          # the naive forecast looks this far back for a measured slot


def metrics(actual, pred):
    """MAE and RMSE in percentage points of the occupancy rate; MAPE on cells with actual > 0."""
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    if np.isnan(p).any():
        raise ValueError(f"{np.isnan(p).sum()} cells without a forecast")
    err = p - a
    nz = a > 0
    return {"MAE": 100 * np.abs(err).mean(),
            "RMSE": 100 * np.sqrt((err ** 2).mean()),
            "MAPE": 100 * np.abs(err[nz] / a[nz]).mean(),
            "n": len(a)}


def naive(grid):
    """Same slot yesterday; if yesterday has no reading, the latest of the 7 days before."""
    wide = grid.pivot_table(index=["otopark_kodu", "tarih"], columns="dilim", values="oran", dropna=False)
    # within each car park: carry the last reading of each slot forward, then move it one day on
    past = wide.groupby(level="otopark_kodu").transform(
        lambda d: d.ffill(limit=LOOKBACK_DAYS - 1).shift(1))
    pred = past.stack(future_stack=True).rename("tahmin")
    return grid.join(pred, on=["otopark_kodu", "tarih", "dilim"])["tahmin"]


def sarima_forecasts(grid, candidates, fit_until, start_day, end_day):
    """Day-ahead SARIMA forecasts for every car park and candidate, fitted on the days before
    fit_until, for the days from start_day up to (not including) end_day, which may lie past
    the last day of the data.

    The fits run in parallel processes, one per CPU thread. Returns {candidate: forecast column
    aligned with grid (NaN outside the forecast days)} and {candidate: (seconds, warnings)}.
    """
    days = np.sort(grid["tarih"].unique())               # every car park has every day (full grid)
    first_slot = lambda day: int(np.searchsorted(days, np.datetime64(day, "ns"))) * SLOTS_PER_DAY  # noqa: E731
    fit_end, start, end = first_slot(fit_until), first_slot(start_day), first_slot(end_day)

    jobs = []
    for park, part in grid.sort_values(["otopark_kodu", "tarih", "dilim"]).groupby("otopark_kodu"):
        y = part["oran"].to_numpy(float)
        weekend = (part["tarih"].dt.day_of_week >= 5).to_numpy()
        jobs += [(park, y, weekend, cand, fit_end, start, end) for cand in candidates]

    workers = os.cpu_count() or 1
    print(f"  {len(jobs)} SARIMA fits ({len(jobs) // len(candidates)} car parks x {len(candidates)} "
          f"candidates) on {workers} processes ...", flush=True)
    t0, done, preds, cost = time.perf_counter(), 0, {}, {c: [0.0, 0] for c in candidates}
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        for fut in as_completed(pool.submit(sarima.job, j) for j in jobs):
            park, cand, pred, n_warn, secs = fut.result()
            preds[(park, cand)] = np.clip(pred, 0, None)
            cost[cand][0] += secs
            cost[cand][1] += n_warn
            done += 1
            if done % max(1, len(jobs) // 10) == 0 or done == len(jobs):
                print(f"    {done:4}/{len(jobs)}  {time.perf_counter() - t0:6.0f} s", flush=True)

    window = (grid["tarih"] >= start_day) & (grid["tarih"] < end_day)
    order = grid.sort_values(["otopark_kodu", "tarih", "dilim"]).index
    columns = {}
    for cand in candidates:
        col = np.full(len(grid), np.nan)
        rows = order[window.loc[order].to_numpy()]
        parks = grid.loc[rows, "otopark_kodu"].to_numpy()
        values = np.concatenate([preds[(p, cand)] for p in dict.fromkeys(parks)])
        col[grid.index.get_indexer(rows)] = values
        columns[cand] = col
    return columns, cost


def report(name, part, pred, extra=""):
    m = metrics(part["oran"], pred)
    print(f"  {name:36} MAE {m['MAE']:5.2f}  RMSE {m['RMSE']:5.2f}  MAPE {m['MAPE']:6.1f} %{extra}")
    return m


def pick(names, scores):
    """Rule fixed beforehand: lowest validation MAE (to 2 decimals); ties to the earlier one."""
    return min(range(len(names)), key=lambda k: (round(scores[k]["MAE"], 2), k))


def weekday_table(part):
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    print(f"        {'naive':>7} {'SARIMA':>7} {'XGBoost':>8}")
    for wd, rows in part.groupby(part["tarih"].dt.day_of_week):
        maes = [metrics(rows["oran"], rows[c])["MAE"] for c in MODELS]
        print(f"  {days[wd]}   {maes[0]:7.2f} {maes[1]:7.2f} {maes[2]:8.2f}   ({len(rows)} cells)")


def shap_impact(model, rows):
    import shap                 # here, not at the top: the SARIMA worker processes re-import this file
    explanation = shap.TreeExplainer(model)(rows[xgb.FEATURES])
    impact = np.abs(explanation.values).mean(axis=0) * 100
    for f, v in sorted(zip(xgb.FEATURES, impact), key=lambda t: -t[1]):
        print(f"  {f:24} {v:5.2f}")
    return explanation


def validate(grid):
    """Steps 4-6: every candidate fitted on 4 Oct - 21 Nov and scored on 22 Nov - 5 Dec."""
    is_val = ((grid["donem"] == "val") & grid["oran"].notna()).to_numpy()
    val = grid[is_val]
    rows = []                                      # [model, metrics, fit seconds, warnings, chosen]

    print("SARIMA candidates: fitted on 4 Oct - 21 Nov, day-ahead forecasts for 22 Nov - 5 Dec")
    columns, cost = sarima_forecasts(grid, sarima.CANDIDATES, VAL_START, VAL_START, TEST_START)
    print(f"\nValidation (22 Nov - 5 Dec, {is_val.sum()} cells), error in percentage points of occupancy rate")
    rows.append(["naive", report("naive", val, val["naive"]), 0.0, 0, 1])
    s_scores = []
    for cand in sarima.CANDIDATES:
        secs, n_warn = cost[cand]
        m = report(sarima.name(*cand), val, columns[cand][is_val],
                   f"   fit {secs:5.0f} s, {n_warn} convergence warnings")
        s_scores.append(m)
        rows.append([sarima.name(*cand), m, secs, n_warn, 0])
    k = pick(sarima.CANDIDATES, s_scores)
    best_s = sarima.CANDIDATES[k]
    rows[1 + k][4] = 1
    print(f"  -> chosen: {sarima.name(*best_s)}")

    print("\nXGBoost settings: fitted on 4 Oct - 21 Nov, scored on 22 Nov - 5 Dec")
    feat = xgb.add_features(grid)
    train_rows = feat[(feat["tarih"] < VAL_START) & feat["oran"].notna()]
    val_rows = feat[is_val]
    x_scores, x_preds = [], []
    for params in xgb.GRID:
        t = time.perf_counter()
        pred = xgb.predict(xgb.fit(train_rows, params), val_rows)
        secs = time.perf_counter() - t
        m = report(xgb.name(params), val_rows, pred, f"   fit {secs:5.1f} s")
        x_scores.append(m)
        x_preds.append(pred)
        rows.append([xgb.name(params), m, secs, 0, 0])
    k = pick(xgb.GRID, x_scores)
    best_x = xgb.GRID[k]
    rows[len(rows) - len(xgb.GRID) + k][4] = 1
    print(f"  -> chosen: {xgb.name(best_x)} ({len(train_rows)} training rows)")

    val = val.assign(sarima=columns[best_s][is_val], xgboost=x_preds[k])
    print("\nValidation, the three chosen models")
    scores = {col: report(label, val, val[col]) for col, label in
              zip(MODELS, ("naive", sarima.name(*best_s), xgb.name(best_x)))}
    print("\nMAE by weekday of the forecast day (validation)")
    weekday_table(val)

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "val_search.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "MAE", "RMSE", "MAPE", "cells", "fit_seconds", "convergence_warnings", "chosen"])
        for model, m, secs, n_warn, chosen in rows:
            w.writerow([model, f"{m['MAE']:.3f}", f"{m['RMSE']:.3f}", f"{m['MAPE']:.2f}", m["n"],
                        f"{secs:.1f}", n_warn, chosen])
    return best_s, best_x, scores


def test(grid, best_s, best_x):
    """Step 7: the chosen settings refitted on 4 Oct - 5 Dec, the test weeks scored once."""
    print("\n" + "=" * 90)
    print("TEST: chosen settings refitted on 4 Oct - 5 Dec, day-ahead forecasts for 6 - 19 Dec")
    columns, _ = sarima_forecasts(grid, [best_s], TEST_START, TEST_START, grid["tarih"].max() + np.timedelta64(1, "D"))
    grid["sarima"] = columns[best_s]
    feat = xgb.add_features(grid)
    model = xgb.fit(feat[(feat["tarih"] < TEST_START) & feat["oran"].notna()], best_x)
    is_test = (grid["donem"] == "test").to_numpy()
    grid["xgboost"] = np.nan
    grid.loc[is_test, "xgboost"] = xgb.predict(model, feat[is_test])

    scored = grid[is_test & grid["oran"].notna().to_numpy()]
    print(f"\nTest (6 - 19 Dec, {len(scored)} cells), error in percentage points of occupancy rate")
    scores = {col: report(label, scored, scored[col]) for col, label in
              zip(MODELS, ("naive", sarima.name(*best_s), xgb.name(best_x)))}
    print("\nMAE by weekday of the forecast day (test)")
    weekday_table(scored)
    print("\nSHAP, XGBoost on test: mean |contribution| in percentage points")
    explanation = shap_impact(model, feat[is_test & grid["oran"].notna().to_numpy()])
    return scores, explanation


def save(grid, val_scores, test_scores, explanation, run_ts):
    """Metrics to model_metrikleri and results/forecast/test_metrics.csv, test forecasts to
    doluluk_tahminleri, figures to results/forecast/."""
    long_rows = [("forecast", model, metric.lower(), round(float(m[metric]), 4), split, run_ts)
                 for split, scores in (("val", val_scores), ("test", test_scores))
                 for model, m in scores.items() for metric in ("MAE", "RMSE", "MAPE", "n")]
    with open(RESULTS / "test_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "model_name", "metric", "value", "dataset_split", "run_ts"])
        w.writerows([r[:5] + (r[5].isoformat(),) for r in long_rows])

    test_rows = grid[(grid["donem"] == "test").to_numpy()]
    forecasts = []
    for col in MODELS:
        part = test_rows[test_rows[col].notna()]
        forecasts += list(zip(part["otopark_kodu"], [col] * len(part), part["zaman"].dt.to_pydatetime(),
                              (part[col] * part["kapasite"]).round(2).astype(float),
                              [None if np.isnan(v) else float(v) for v in part["doluluk"]],
                              [run_ts] * len(part)))
    conn = connect()
    cur = conn.cursor()
    cur.executemany("""INSERT INTO model_metrikleri (gorev, model_adi, metrik, deger, veri_bolumu, calisma_zamani)
                       VALUES (%s, %s, %s, %s, %s, %s) ON DUPLICATE KEY UPDATE deger = VALUES(deger)""", long_rows)
    # the table has no unique key: replace this script's earlier forecasts instead of adding copies
    cur.execute("DELETE FROM doluluk_tahminleri WHERE model_adi IN (%s, %s, %s)", MODELS)
    deleted = cur.rowcount
    for i in range(0, len(forecasts), 2000):
        cur.executemany("""INSERT INTO doluluk_tahminleri
                           (otopark_kodu, model_adi, hedef_zaman, tahmin, gercek, olusturma_zamani)
                           VALUES (%s, %s, %s, %s, %s, %s)""", forecasts[i:i + 2000])
    conn.commit()
    print(f"\nmodel_metrikleri: {len(long_rows)} rows (task forecast, val and test)")
    print(f"doluluk_tahminleri: {deleted} old rows removed, {len(forecasts)} test forecasts written")

    print("\nExample query: test error of each model in vehicles, from doluluk_tahminleri")
    cur.execute("""
        SELECT model_adi, COUNT(*) AS hucre, ROUND(AVG(ABS(tahmin - gercek)), 1) AS ort_mutlak_hata_arac
        FROM doluluk_tahminleri
        WHERE gercek IS NOT NULL AND model_adi IN ('naive', 'sarima', 'xgboost')
        GROUP BY model_adi
        ORDER BY ort_mutlak_hata_arac""")
    for row in cur.fetchall():
        print("  {:8} {:5} cells  {:6} vehicles".format(*row))
    conn.close()

    figures(grid, test_scores, explanation)
    print(f"\nwritten {RESULTS}/: val_search.csv, test_metrics.csv, test_example.png, test_errors.png, "
          f"test_weekday.png, shap_test.png")


def figures(grid, test_scores, explanation):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    labels = {"naive": "Naif (dünün aynı saati)", "sarima": "SARIMA", "xgboost": "XGBoost"}
    colors = {"naive": "#9e9e9e", "sarima": "#1f77b4", "xgboost": "#d62728"}
    scored = grid[(grid["donem"] == "test") & grid["oran"].notna()]

    # one car park over the test weeks: the one with the median XGBoost error (a typical case,
    # chosen by a rule rather than by eye)
    per_park = scored.groupby("otopark_kodu").apply(
        lambda d: np.abs(d["xgboost"] - d["oran"]).mean(), include_groups=False).sort_values()
    park = per_park.index[len(per_park) // 2]
    part = grid[(grid["otopark_kodu"] == park) & (grid["donem"] == "test")].sort_values("zaman")
    x = np.arange(len(part))
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(x, part["oran"] * 100, color="black", lw=2, label="Gerçek")
    for col in MODELS:
        ax.plot(x, part[col] * 100, color=colors[col], lw=1.2, label=labels[col])
    day_starts = x[part["dilim"].to_numpy() == 0]
    gun = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]
    ax.set_xticks(day_starts + 8.5, [f"{gun[d.day_of_week]} {d.day}" for d in part["tarih"].iloc[day_starts]],
                  fontsize=8)
    for d in day_starts:
        ax.axvline(d - 0.5, color="#dddddd", lw=0.8, zorder=0)
    ax.set_ylabel("Doluluk (%)")
    ax.set_title(f"{park}: test dönemi (6-19 Aralık 2016), her gün 08:00-16:30, bir gün önceden tahmin")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8, ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "test_example.png", dpi=150)
    plt.close(fig)

    # error of the three models on the test weeks
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.38
    for j, metric in enumerate(("MAE", "RMSE")):
        vals = [test_scores[c][metric] for c in MODELS]
        bars = ax.bar(np.arange(3) + (j - 0.5) * width, vals, width, label=metric,
                      color=["#4c72b0", "#a6bddb"][j])
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xticks(np.arange(3), [labels[c] for c in MODELS], fontsize=9)
    ax.set_ylabel("Hata (doluluk oranının yüzde puanı)")
    ax.set_title("Test dönemi hataları (6-19 Aralık, düşük daha iyi)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "test_errors.png", dpi=150)
    plt.close(fig)

    # error by weekday
    days = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.27
    for j, col in enumerate(MODELS):
        maes = [np.abs(g[col] - g["oran"]).mean() * 100 for _, g in scored.groupby(scored["tarih"].dt.day_of_week)]
        ax.bar(np.arange(7) + (j - 1) * width, maes, width, label=labels[col], color=colors[col])
    ax.set_xticks(np.arange(7), days)
    ax.set_ylabel("MAE (yüzde puan)")
    ax.set_title("Test dönemi: tahmin edilen güne göre ortalama mutlak hata")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "test_weekday.png", dpi=150)
    plt.close(fig)

    # SHAP: every test cell is a dot; colour = the feature's value, position = its push on the forecast
    shown = shap.Explanation(values=explanation.values * 100, base_values=explanation.base_values * 100,
                             data=explanation.data, feature_names=xgb.FEATURES)
    shap.plots.beeswarm(shown, show=False, max_display=len(xgb.FEATURES))
    fig = plt.gcf()
    fig.axes[0].set_xlabel("SHAP değeri: tahmine katkı (yüzde puan)")
    colorbar = fig.axes[-1]
    colorbar.set_ylabel("Özniteliğin değeri")
    colorbar.set_yticklabels(["Düşük", "Yüksek"])
    fig.suptitle("XGBoost, test dönemi: hangi öznitelik tahmini ne kadar etkiledi", fontsize=11)
    fig.set_size_inches(9, 4.5)
    fig.tight_layout()
    fig.savefig(RESULTS / "shap_test.png", dpi=150)
    plt.close(fig)


def main():
    run_ts = datetime.now().replace(microsecond=0)
    grid = load_grid().reset_index(drop=True)
    grid["naive"] = naive(grid)
    best_s, best_x, val_scores = validate(grid)
    test_scores, explanation = test(grid, best_s, best_x)
    save(grid, val_scores, test_scores, explanation, run_ts)


if __name__ == "__main__":
    main()
