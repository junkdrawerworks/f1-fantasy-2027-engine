"""Turn a practice session's laps into the pace gaps the simulator's overrides take."""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_LONG_RUN = 5  # laps in a row that count as a race simulation


def practice_pace(laps: pd.DataFrame) -> pd.DataFrame:
    """Per driver: ``short_run_pct`` and ``long_run_pct`` gaps to the quickest, and laps run.

    ``laps`` is what either client's ``laps`` returns. The short run is the driver's best
    lap. The long run is the median lap of their best stint of at least five consecutive
    laps, leaving out in/out laps and anything 3% off that stint's own median (traffic,
    cool-down laps). Fuel and tyres are unknown, so this is a guide, not a measurement.
    """
    timed = laps[laps["lap_time_s"].notna() & ~laps["is_out_lap"]].sort_values(["driver_id", "lap_number"])
    if timed.empty:
        return pd.DataFrame(columns=["driver_id", "laps", "short_run_pct", "long_run_pct"])
    best = timed.groupby("driver_id")["lap_time_s"].min()
    runs = {driver: _long_run(group, best[driver]) for driver, group in timed.groupby("driver_id")}
    long = pd.Series(runs, dtype=float).reindex(best.index)
    out = pd.DataFrame(
        {
            "driver_id": best.index,
            "laps": timed.groupby("driver_id").size().to_numpy(),
            "short_run_pct": (100 * (best / best.min() - 1)).round(3).to_numpy(),
            "long_run_pct": (100 * (long / long.min() - 1)).round(3).to_numpy(),
        }
    )
    return out.sort_values("short_run_pct").reset_index(drop=True)


def _long_run(group: pd.DataFrame, best: float) -> float:
    # A push lap or two aside, race-pace laps sit within ~12% of the driver's best.
    steady = group[group["lap_time_s"] < 1.12 * best]
    stint = (steady["lap_number"].diff() != 1).cumsum()
    medians = []
    for _, run in steady.groupby(stint):
        times = run["lap_time_s"].to_numpy()
        times = times[np.abs(times / np.median(times) - 1) < 0.03]
        if len(times) >= MIN_LONG_RUN:
            medians.append(np.median(times))
    return min(medians) if medians else float("nan")


def load_practice(year: int, location: str, session: str) -> pd.DataFrame:
    """Practice pace from FastF1 if an F1 account is set up, else from OpenF1."""
    import os

    from data.fastf1_client import FastF1Client, TimingUnavailable
    from data.openf1_client import OpenF1Client

    if os.environ.get("F1_USERNAME") and os.environ.get("F1_PASSWORD"):
        try:
            return practice_pace(FastF1Client().laps(year, location, session))
        except TimingUnavailable:
            pass
    api = OpenF1Client()
    return practice_pace(api.laps(api.session_key(year, location, session)))
