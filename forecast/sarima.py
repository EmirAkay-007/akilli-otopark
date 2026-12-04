"""SARIMA, one model per car park, with a daily season of 18 half-hour slots.

The series of a car park is its grid column in time order: day after day, 18 slots a day,
NaN where nothing was measured. The night is not in the data, so 16:30 is followed by 08:00
of the next day; the seasonal part (18 steps back = the same slot yesterday) carries most of
the day-to-day link.

Day-ahead forecasts with fixed parameters: the model is fitted once on the fitting period.
For the days being scored, the Kalman filter runs over the data with those parameters, and
the 18 slots of each day are forecast dynamically from that day's first slot: up to the
evening before, measured values are used; within the day, only the model's own forecasts.
That is what a forecast made each evening for the next day would have known.

The optional exogenous variable is a weekend flag (Saturday or Sunday), known in advance.
"""
import time
import warnings

import numpy as np
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

SEASON = 18
MAX_ITER = 200      # optimiser steps; statsmodels' default of 50 often stopped before converging

# The candidates, fixed before any of them was scored. Each is tried without and with the
# weekend flag; the one with the lowest validation MAE (all car parks together) is used for
# every car park. Ties go to the simpler one, which is the earlier one in this list.
ORDERS = [
    ((1, 0, 0), (0, 1, 1, SEASON)),   # last slot + change from yesterday, yesterday's error
    ((2, 0, 0), (0, 1, 1, SEASON)),   # two slots back
    ((1, 0, 1), (0, 1, 1, SEASON)),   # + the last slot's error
    ((1, 0, 0), (1, 1, 1, SEASON)),   # + yesterday's change itself (seasonal AR)
]
CANDIDATES = [(order, sorder, weekend) for weekend in (False, True) for order, sorder in ORDERS]


def name(order, sorder, weekend):
    p, d, q = order
    P, D, Q, s = sorder
    return f"SARIMA({p},{d},{q})({P},{D},{Q},{s})" + ("+weekend" if weekend else "")


def day_ahead(y, weekend_flag, order, sorder, use_weekend, fit_end, start, end):
    """Fit on y[:fit_end]; forecast every day in y[start:end] from the evening before.

    y: one car park's occupancy rates in time order, a whole number of days, NaN = missing.
    Returns (forecasts for y[start:end], number of convergence warnings).
    """
    exog = weekend_flag.reshape(-1, 1).astype(float) if use_weekend else None
    cut = (lambda a, n: None if a is None else a[:n])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        res = SARIMAX(y[:fit_end], exog=cut(exog, fit_end), order=order, seasonal_order=sorder).fit(disp=False, maxiter=MAX_ITER)
        full = res.apply(y[:end], exog=cut(exog, end))
        pred = np.concatenate([
            full.get_prediction(start=k, end=k + SEASON - 1, dynamic=True).predicted_mean
            for k in range(start, end, SEASON)])
    n_warn = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    return pred, n_warn


def job(args):
    """One (car park, candidate) fit, for a process pool: returns its forecasts and timing."""
    park, y, weekend_flag, cand, fit_end, start, end = args
    t = time.perf_counter()
    pred, n_warn = day_ahead(y, weekend_flag, *cand, fit_end, start, end)
    return park, cand, pred, n_warn, time.perf_counter() - t
