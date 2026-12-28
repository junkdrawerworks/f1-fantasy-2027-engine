"""How quick each car and driver is, updated after every round.

A Kalman filter over one shared picture of the field. A driver's qualifying gap is their car
plus themselves; their race gap is the same pace scaled up, plus small race-only differences
for car and driver. Cars drift from round to round as they are developed, drivers barely
move. Car and driver are told apart by team-mates and by drivers who change teams, so a
rookie starts from the car and earns the rest.

Everything is in % of lap time, lower is quicker, and only differences mean anything: each
session gets a free constant for how far off everyone was.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RatingParams:
    """Standard deviations as a share of the field's spread, because seasons differ: 2026's
    gaps were twice 2025's. Tuned on those two seasons (``scripts/tune_ratings.py``)."""

    car_start: float = 0.37  # knowing nothing
    driver_start: float = 0.29
    car_drift: float = 0.065  # per round
    driver_drift: float = 0.026
    quali_noise: float = 0.38
    race_noise: float = 0.52
    car_race: float = 0.16  # how far a car's race pace can stray from what qualifying implies
    driver_race: float = 0.19
    weekend_form: float = 0.23  # how far a car's whole weekend strays from its level
    power: float = 0.1  # car's gain at a pure power track
    race_scale: float = 1.5  # race gaps against qualifying gaps; not a share
    outlier: float = 2.5  # standard deviations beyond which a result counts for less

    def scaled(self, spread: float, race_scale: float) -> RatingParams:
        """The same in % of lap time, for a season with this spread."""
        shares = {f.name: getattr(self, f.name) * spread for f in fields(self)}
        return RatingParams(**shares | {"race_scale": race_scale, "outlier": self.outlier})

    def for_season(self, results: pd.DataFrame) -> RatingParams:
        """Scaled to the results so far: a typical round's spread, and how much wider race gaps
        are. Both lean on a prior worth a few rounds."""
        rounds = results.groupby("round")
        spread = _lean(rounds["quali_gap_pct"].apply(_spread), TYPICAL_SPREAD, 1.0)
        ratio = rounds["race_gap_pct"].apply(_spread) / rounds["quali_gap_pct"].apply(_spread)
        return self.scaled(spread, _lean(ratio, self.race_scale, 3.0))


TYPICAL_SPREAD = 0.8  # % of lap time


def _spread(gaps: pd.Series) -> float:
    """Standard deviation of the middle of the field, so one bad session does not set it."""
    q = gaps.dropna().quantile([0.2, 0.8])
    return float(q.iloc[1] - q.iloc[0]) / 1.683


def _lean(values: pd.Series, prior: float, weight: float) -> float:
    values = values[np.isfinite(values) & (values > 0)]
    if values.empty:
        return prior
    return float(np.exp((weight * np.log(prior) + len(values) * np.log(values).median()) / (weight + len(values))))


DRIVER_SHARE = 0.6  # of a weekend's form; the rest is the car's (as in the simulator)
FREE_CONSTANT = 1e2  # variance of each session's shared offset: large enough to be anything


@dataclass
class Ratings:
    teams: tuple[str, ...]
    drivers: tuple[str, ...]
    mean: np.ndarray
    cov: np.ndarray
    params: RatingParams = field(default_factory=RatingParams)

    # Layout of the state: car, power, car_race (one per team), then driver, driver_race.

    @classmethod
    def start(
        cls,
        teams: dict[str, tuple[float, float]],
        drivers: dict[str, tuple[float, float]] | None = None,
        params: RatingParams | None = None,
    ) -> Ratings:
        """``teams`` and ``drivers`` map ids to (gap, standard deviation) before the first round."""
        p = params or RatingParams()
        drivers = drivers or {}
        n = len(teams)
        t_mean, t_sd = (np.array([v[i] for v in teams.values()], float) for i in (0, 1))
        d_mean, d_sd = (np.array([v[i] for v in drivers.values()], float) for i in (0, 1))
        m = len(drivers)
        mean = np.r_[t_mean, np.zeros(2 * n), d_mean, np.zeros(m)]
        sd = np.r_[t_sd, np.full(n, p.power), np.full(n, p.car_race), d_sd, np.full(m, p.driver_race)]
        return cls(tuple(teams), tuple(drivers), mean, np.diag(sd**2), p)

    def with_driver(self, driver: str, mean: float = 0.0) -> Ratings:
        """Add someone new, as an average driver we know nothing about."""
        if driver in self.drivers:
            return self
        c, m = 3 * len(self.teams), len(self.drivers)
        spots = [c + m, c + 2 * m]
        p = self.params
        new_mean = np.insert(self.mean, spots, [mean, 0.0])
        cov = np.insert(np.insert(self.cov, spots, 0.0, axis=0), spots, 0.0, axis=1)
        i, j = c + m, c + 2 * m + 1
        cov[i, i], cov[j, j] = p.driver_start**2, p.driver_race**2
        return replace(self, drivers=(*self.drivers, driver), mean=new_mean, cov=cov)

    def ahead(self, rounds: int = 1) -> Ratings:
        """The same picture ``rounds`` later: no news, less certainty."""
        n, m, p = len(self.teams), len(self.drivers), self.params
        add = np.r_[
            np.full(n, p.car_drift**2),
            np.zeros(n),
            np.full(n, (0.25 * p.car_drift) ** 2),
            np.full(m, p.driver_drift**2),
            np.zeros(m),
        ]
        return replace(self, cov=self.cov + rounds * np.diag(add))

    def _rows(self, drivers, teams, power: float, *, race: bool) -> np.ndarray:
        n, m = len(self.teams), len(self.drivers)
        c = np.array([self.teams.index(t) for t in teams], dtype=int)
        d = np.array([self.drivers.index(x) for x in drivers], dtype=int)
        k = np.arange(len(c))
        h = np.zeros((len(c), 3 * n + 2 * m))
        scale = self.params.race_scale if race else 1.0
        h[k, c] = scale
        h[k, n + c] = -scale * power
        h[k, 3 * n + d] = scale
        if race:
            h[k, 2 * n + c] = 1.0
            h[k, 3 * n + m + d] = 1.0
        return h

    def update(self, result: pd.DataFrame, power: float = 0.0) -> tuple[Ratings, float]:
        """Learn from one round. ``result`` has ``driver, team, quali_gap_pct, race_gap_pct``.

        Also returns the log-likelihood of the round given what was known before it.
        """
        now = self
        for driver in result["driver"]:
            now = now.with_driver(driver)
        h, y, noise, session, who, car = [], [], [], [], [], []
        for race, column in ((False, "quali_gap_pct"), (True, "race_gap_pct")):
            seen = result[result[column].notna()]
            if len(seen) < 2:
                continue
            h.append(now._rows(seen["driver"], seen["team"], power, race=race))
            y.append(seen[column].to_numpy(float))
            noise.append(np.full(len(seen), now.params.race_noise if race else now.params.quali_noise))
            session.append(np.full(len(seen), race))
            who.append(seen["driver"].to_numpy(str))
            car.append(seen["team"].to_numpy(str))
        if not h:
            return now, 0.0
        H, Y, sd, kind = np.vstack(h), np.concatenate(y), np.concatenate(noise), np.concatenate(session)
        name, team = np.concatenate(who), np.concatenate(car)
        # A good or bad weekend shows in both sessions, and partly in the team-mate's car too.
        scale = np.where(kind, now.params.race_scale, 1.0)
        same = DRIVER_SHARE * (name[:, None] == name) + (1 - DRIVER_SHARE) * (team[:, None] == team)
        form = now.params.weekend_form**2 * scale[:, None] * scale * same
        shared = FREE_CONSTANT * (kind[:, None] == kind)
        S = H @ now.cov @ H.T + form + shared
        gap = Y - H @ now.mean
        # How odd is each result once the session's shared offset is taken off?
        centre = np.array([np.median(gap[kind == k]) for k in kind])
        z = np.abs(gap - centre) / np.sqrt(np.diag(S) - FREE_CONSTANT + sd**2)
        sd = sd * np.maximum(1.0, z / now.params.outlier)
        S = S + np.diag(sd**2)
        L = np.linalg.cholesky(S)
        white = np.linalg.solve(L, gap)
        gain = np.linalg.solve(S, H @ now.cov).T
        keep = np.eye(len(now.mean)) - gain @ H
        cov = keep @ now.cov @ keep.T + gain @ (np.diag(sd**2) + form + shared) @ gain.T
        loglik = -0.5 * float(white @ white) - float(np.log(np.diag(L)).sum()) - 0.5 * len(Y) * np.log(2 * np.pi)
        return replace(now, mean=now.mean + gain @ gap, cov=(cov + cov.T) / 2), loglik

    def pace(self, drivers, teams, power: float = 0.0, *, race: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Mean and covariance of the gap for each driver in the given car."""
        now = self
        for driver in drivers:
            now = now.with_driver(driver)
        h = now._rows(drivers, teams, power, race=race)
        return h @ now.mean, h @ now.cov @ h.T

    def power_gain(self) -> dict[str, float]:
        n = len(self.teams)
        return dict(zip(self.teams, self.mean[n : 2 * n].tolist(), strict=True))
