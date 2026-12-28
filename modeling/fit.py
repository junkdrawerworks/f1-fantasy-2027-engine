"""Update the simulator's field with what this season's results have shown.

Your numbers in ``drivers.csv`` and ``constructors.csv`` (plus testing) are the starting point.
Every finished round then moves them, by as much as the evidence deserves. Nothing is written
back, so running it twice counts nothing twice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from modeling.ratings import TYPICAL_SPREAD, RatingParams, Ratings
from modeling.reliability import update_retirements, update_stops
from simulator.field import Field, Race


def start_ratings(field: Field, params: RatingParams | None = None) -> Ratings:
    """The field before the season, as car + driver. A team's level is its two cars' average;
    what separates team-mates is put down to the drivers. ``pace_sd_pct`` says how sure it is."""
    p = params or RatingParams().scaled(TYPICAL_SPREAD, RatingParams().race_scale)
    quali, race = field.quali_pace, field.race_pace
    teams: dict[str, tuple[float, float]] = {}
    drivers: dict[str, tuple[float, float]] = {}
    for c, team in enumerate(field.constructors):
        pair = np.flatnonzero(field.team_of == c)
        teams[team] = (float(quali[pair].mean()), float(field.pace_sd[pair].mean()))
        for i in pair:
            unsure = min(p.driver_start, float(field.pace_sd[i]))
            drivers[field.drivers[i]] = (float(quali[i] - quali[pair].mean()), unsure)
    start = Ratings.start(teams, drivers, p)
    n, m = len(teams), len(drivers)
    # What your race pace says beyond qualifying pace. The simulator's race gaps are on the
    # qualifying scale; the ratings' are as wide as they are in life.
    extra = p.race_scale * (race - quali)
    by_team = np.array([extra[field.team_of == c].mean() for c in range(n)])
    start.mean[n : 2 * n] = field.power_affinity
    start.mean[2 * n : 3 * n] = by_team
    start.mean[3 * n + m :] = extra - by_team[field.team_of]
    return start


def learn(
    field: Field,
    results: pd.DataFrame,
    stops: pd.DataFrame,
    races: dict[int, Race] | None = None,
    *,
    params: RatingParams | None = None,
) -> Field:
    """``field`` after the rounds in ``results``. With no results it comes back untouched."""
    if results.empty:
        return field
    ratings = rate(field, results, races, params=params)
    p = ratings.params
    teams = [field.constructors[c] for c in field.team_of]
    quali, cov = ratings.pace(field.drivers, teams)
    race, race_cov = ratings.pace(field.drivers, teams, race=True)
    race, race_cov = race / p.race_scale, race_cov / p.race_scale**2
    # Only gaps matter, so what counts is how unsure each car is relative to the field.
    unsure = (_relative_var(cov) + _relative_var(race_cov)) / 2
    gain = ratings.power_gain()
    out = field.replace(
        quali_pace=quali - quali.min(),
        race_pace=race - race.min(),
        pace_sd=np.sqrt(unsure + p.weekend_form**2),
        power_affinity=np.array([gain[t] for t in field.constructors]),
    )
    return update_stops(update_retirements(out, results), stops)


def rate(
    field: Field,
    results: pd.DataFrame,
    races: dict[int, Race] | None = None,
    *,
    params: RatingParams | None = None,
) -> Ratings:
    ratings = start_ratings(field, (params or RatingParams()).for_season(results))
    known = results[results["team"].isin(field.constructors)]
    last = 0
    for number in sorted(known["round"].astype(int).unique().tolist()):
        rows = known[known["round"] == number]
        if last:
            ratings = ratings.ahead(number - last)
        power = races[number].power_index if races and number in races else 0.0
        ratings, _ = ratings.update(rows.rename(columns={"driver_id": "driver"}), power)
        last = number
    return ratings.ahead(1)


def _relative_var(cov: np.ndarray) -> np.ndarray:
    n = len(cov)
    centre = np.eye(n) - 1 / n
    return np.diag(centre @ cov @ centre.T)
