"""What a race weekend says about each car: one qualifying gap and one race gap per driver.

Both come from the same idea. A lap time is the driver's own pace times whatever everyone had
to deal with at that moment (track evolution, fuel, weather, safety cars), so fitting
``log time = driver + moment`` and keeping the driver part compares like with like.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_RACE_LAPS = 8


def two_way(times: np.ndarray, *, rounds: int = 30, cut: float = 0.015) -> np.ndarray:
    """Driver effects (rows) of ``log(times) = row + column``, robust to odd laps.

    ``times`` is ``(drivers, moments)`` with NaN where there is no lap. Medians ignore the odd bad
    lap; a final pass averages what is within ``cut`` of the fit. Rows with no usable lap are NaN.
    """
    y = np.log(times)
    row = np.zeros(len(y))
    with np.errstate(all="ignore"):
        for _ in range(rounds):
            col = _nan(np.nanmedian, y - row[:, None], 0)
            new = _nan(np.nanmedian, y - col, 1)
            done = np.nanmax(np.abs(new - row), initial=0) < 1e-7
            row = np.where(np.isnan(new), 0, new)
            if done:
                break
        for _ in range(rounds):
            residual = y - row[:, None] - col
            kept = np.where(np.abs(residual) < cut, y, np.nan)
            col = _nan(np.nanmean, kept - row[:, None], 0)
            row = np.nan_to_num(_nan(np.nanmean, kept - col, 1))
        empty = np.isnan(kept).all(1)
    return np.where(empty, np.nan, row)


def _nan(func, values: np.ndarray, axis: int) -> np.ndarray:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices stay NaN
        return func(values, axis=axis)


def _gap(row: np.ndarray) -> np.ndarray:
    return 100 * (np.exp(row - np.nanmin(row)) - 1) if np.isfinite(row).any() else row


def qualifying_gaps(best_laps: pd.DataFrame) -> pd.Series:
    """% gap to the quickest car. ``best_laps`` has one row per driver and a column per segment
    (Q1, Q2, Q3), in seconds, blank where the driver did not take part or set no time."""
    table = best_laps.astype(float)
    table = table.where(table < 1.07 * table.min(axis=0))  # a banker or a mistake, not pace
    # With at most three laps a driver there is nothing to be robust about: least squares.
    y = np.log(table.to_numpy())
    ok = np.isfinite(y)
    row = np.zeros(len(y))
    for _ in range(200):
        col = _nan(np.nanmean, y - row[:, None], 0)
        row = np.nan_to_num(_nan(np.nanmean, y - np.nan_to_num(col), 1))
    row = np.where(ok.any(1), row, np.nan)
    return pd.Series(_gap(row), index=best_laps.index, name="quali_gap_pct")


def race_gaps(laps: pd.DataFrame, stops: pd.DataFrame) -> pd.DataFrame:
    """% gap to the quickest car on race pace, and how many laps it rests on.

    Leaves out the first lap, laps into and out of the pits, and laps when the whole field was
    slow (safety car, red flag). Tyres are not corrected for.
    """
    use = laps[laps["lap_time_s"].notna() & ~laps["is_out_lap"] & (laps["lap_number"] > 1)]
    pitted = set(zip(stops["driver_id"], stops["lap_number"], strict=True))
    into = [(d, n) in pitted for d, n in zip(use["driver_id"], use["lap_number"], strict=True)]
    use = use[~np.array(into, dtype=bool)]
    wide = use.pivot_table(index="driver_id", columns="lap_number", values="lap_time_s")
    if wide.empty:
        return pd.DataFrame({"race_gap_pct": [], "race_laps": []}, dtype=float)
    typical = wide.median(axis=0)
    wide = wide.loc[:, typical < 1.07 * typical.rolling(15, center=True, min_periods=1).min()]
    row = two_way(wide.to_numpy(float))
    counted = wide.notna().sum(axis=1)
    row = np.where(counted >= MIN_RACE_LAPS, row, np.nan)
    return pd.DataFrame({"race_gap_pct": _gap(row), "race_laps": counted}, index=wide.index)
