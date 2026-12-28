"""Combine what we know about pace: season form, pre-season testing, this weekend's practice."""

from __future__ import annotations

import numpy as np
import pandas as pd

from simulator.field import Field, Overrides

#: Uncertainty of a single test-day or practice headline time as a guide to true pace, in %
#: of lap time. Fuel loads and engine modes are unknown, so testing is worth much less.
TESTING_SD = 0.55
PRACTICE_SHORT_SD = 0.30
PRACTICE_LONG_SD = 0.35


def _recentre(pace: np.ndarray) -> np.ndarray:
    return pace - np.nanmin(pace)


def blend_testing(field: Field, testing: pd.DataFrame | None) -> Field:
    """Precision-weighted average of prior pace and pre-season testing.

    ``testing`` follows the ``testing_pace.csv`` schema. More laps means a bit more trust.
    """
    if testing is None or testing.empty:
        return field
    table = testing.assign(
        short=100 * testing["short_run_gap_s"] / testing["reference_lap_s"],
        long=100 * testing["long_run_gap_s"] / testing["reference_lap_s"],
    )
    laps = table.groupby("driver_id")["laps"].sum()

    def average(col: str) -> pd.Series:
        ok = table[table[col].notna()]
        weight = ok["laps"].clip(lower=1)
        return (ok[col] * weight).groupby(ok["driver_id"]).sum() / weight.groupby(ok["driver_id"]).sum()

    short, long = average("short"), average("long")
    test_sd = TESTING_SD * np.sqrt(1 + 60 / np.maximum([laps.get(d, 0) for d in field.drivers], 1))
    prior_prec = 1 / np.maximum(field.pace_sd, 0.02) ** 2
    out = []
    for prior, seen in ((field.quali_pace, short), (field.race_pace, long)):
        values = np.array([seen.get(d, np.nan) for d in field.drivers], float)
        out.append(_mix(prior, _align(values, prior), prior_prec, 1 / test_sd**2))
    seen_any = np.array([d in short.index or d in long.index for d in field.drivers])
    sd = np.where(seen_any, np.sqrt(1 / (prior_prec + 1 / test_sd**2)), field.pace_sd)
    return field.with_pace(_recentre(out[0]), _recentre(out[1]), sd)


def blend_practice(field: Field, overrides: Overrides) -> Field:
    """Pull pace towards practice gaps, by ``practice_weight``, for the drivers given."""
    w = float(np.clip(overrides.practice_weight, 0, 1))
    if w == 0 or not (overrides.short_run_pct or overrides.long_run_pct):
        return field
    out, touched = [], np.zeros(len(field.drivers), bool)
    for prior, given in (
        (field.quali_pace, overrides.short_run_pct),
        (field.race_pace, overrides.long_run_pct or overrides.short_run_pct),
    ):
        values = _align(np.array([given.get(d, np.nan) for d in field.drivers], float), prior)
        ok = ~np.isnan(values)
        touched |= ok
        out.append(np.where(ok, (1 - w) * prior + w * np.where(ok, values, 0), prior))
    noise = (PRACTICE_SHORT_SD + PRACTICE_LONG_SD) / 2
    blended_sd = np.sqrt(((1 - w) * field.pace_sd) ** 2 + (w * noise * 0.5) ** 2)
    sd = np.where(touched, np.minimum(blended_sd, field.pace_sd), field.pace_sd)
    return field.with_pace(out[0], out[1], sd)


def learn_from_qualifying(field: Field, overrides: Overrides, session_sd: float) -> Field:
    """This weekend's form, seen in qualifying, carries into the race.

    A gap far outside what a car can do is a mistake or a crash, not pace, and is ignored.
    """
    if not overrides.quali_gap_pct:
        return field
    seen = np.array([overrides.quali_gap_pct.get(d, np.nan) for d in field.drivers], float)
    shift = seen - field.quali_pace
    shift -= np.nanmedian(shift)
    total_sd = np.sqrt(field.pace_sd**2 + session_sd**2)
    trust = np.where(np.isnan(shift) | (np.abs(shift) > 3 * total_sd), 0.0, (field.pace_sd / total_sd) ** 2)
    move = trust * np.nan_to_num(shift)
    return field.with_pace(field.quali_pace + move, field.race_pace + move, field.pace_sd * np.sqrt(1 - trust))


def _align(values: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Practice gaps are relative to whoever was quickest *in that list*. Shift them so the
    listed drivers keep their average pace level: entering two drivers' gaps then says
    something about those two, not that one of them is the class of the field."""
    ok = ~np.isnan(values)
    if not ok.any():
        return values
    if ok.sum() == 1:  # one number can only mean "gap to the field's best"
        return values
    return values - values[ok].mean() + prior[ok].mean()


def _mix(prior, seen, prior_prec, seen_prec):
    ok = ~np.isnan(seen)
    mixed = (prior * prior_prec + np.where(ok, seen, 0) * seen_prec) / (prior_prec + seen_prec)
    return np.where(ok, mixed, prior)


def drift(field: Field, weeks_ahead: int, *, weekly_sd: float = 0.045) -> Field:
    """Less certain pace for rounds further out: upgrades and form are a random walk."""
    if weeks_ahead <= 0:
        return field
    sd = np.sqrt(field.pace_sd**2 + weeks_ahead * weekly_sd**2)
    return field.with_pace(field.quali_pace, field.race_pace, sd)
