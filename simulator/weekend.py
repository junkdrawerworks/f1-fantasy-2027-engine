"""The race-weekend Monte Carlo.

Each iteration draws one possible weekend and scores it with :mod:`engine.scoring`:

1. **Form.** A car-wide and a per-driver error on pace, shared by every session, so that
   team-mates and sessions are correlated the way they are in life.
2. **Qualifying.** Three knock-out segments (22 -> 16 -> 10), with noise that grows in the
   wet and a small chance of setting no time.
3. **Grid.** Penalties applied to the qualifying order.
4. **Race.** Finishing time from pace, grid slot and noise; safety cars compress the gaps;
   mechanical and accident retirements scale with race distance; passes follow places made up.
5. **Pit stops.** Every stop drawn from the crew's distribution; the quickest one counts.

Sprint weekends add a sprint-qualifying grid (which scores nothing) and a 100 km Sprint.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from engine.rules import Rules
from engine.scoring import (
    score_constructors,
    score_qualifying,
    score_race,
    total,
    total_no_negative,
)
from simulator.field import PIT_LANE, Field, Overrides, Race
from simulator.pace import blend_practice, learn_from_qualifying

REFERENCE_KM = 305.0  # the distance retirement probabilities are quoted for


@dataclass(frozen=True)
class SimParams:
    """Dispersion constants, tuned on the 2026 season (``scripts/calibrate.py``)."""

    driver_share: float = 0.6  # share of pace uncertainty that is the driver, not the car
    session_sd: float = 0.16  # % lap-time scatter per qualifying segment
    wet_quali_mult: float = 2.6
    no_time_prob: float = 0.016
    no_time_wet_prob: float = 0.05
    race_seconds: float = 5300.0  # a 305 km race
    race_compression: float = 0.62  # how much of the raw pace gap survives to the flag
    grid_cost_s: float = 1.55  # what each grid slot costs, average track
    race_noise_s: float = 14.5
    start_noise: float = 1.5  # places
    wet_race_mult: float = 1.7
    sc_compression: float = 0.62
    wet_dnf_mult: float = 1.7
    wet_persistence: float = 0.65  # chance the race copies qualifying's weather
    pass_base: float = 5.0  # overtakes by a car that finishes where it started
    pass_per_place: float = 0.5
    pass_dispersion: float = 2.0
    sprint_pass_share: float = 0.5
    dotd_temperature: float = 1.0


@dataclass
class WeekendResult:
    """Simulated fantasy points. Asset axis: drivers, then constructors."""

    race: Race
    assets: tuple[str, ...]
    points: np.ndarray  # (N, A)
    points_no_negative: np.ndarray  # (N, A)
    race_points: np.ndarray  # (N, A) Grand Prix part only: what a Final Fix arrival scores
    grid: np.ndarray  # (N, D)
    quali_position: np.ndarray  # (N, D)
    finish: np.ndarray  # (N, D)
    classified: np.ndarray  # (N, D)
    pairs: np.ndarray  # (C, 2) driver indices of each constructor
    categories: dict[str, np.ndarray] = field(repr=False, default_factory=dict)  # means, (A,)

    @property
    def xp(self) -> np.ndarray:
        return self.points.mean(0)

    def summary(self, tail: float = 0.10) -> pd.DataFrame:
        """xP, variance and tail risk per asset.

        ``p10`` is the score beaten 90% of the time; ``cvar10`` is the average of the worst
        10% of weekends; ``p_negative`` is the chance of scoring below zero.
        """
        ordered = np.sort(self.points, axis=0)
        k = max(1, int(round(tail * len(ordered))))
        q = np.quantile(self.points, [0.10, 0.50, 0.90], axis=0)
        n_d = self.grid.shape[1]
        pad = np.full(len(self.assets) - n_d, np.nan)
        return pd.DataFrame(
            {
                "asset_id": self.assets,
                "kind": ["driver"] * n_d + ["constructor"] * len(pad),
                "xp": self.xp,
                "variance": self.points.var(0),
                "sd": self.points.std(0),
                "p10": q[0],
                "median": q[1],
                "p90": q[2],
                "cvar10": ordered[:k].mean(0),
                "p_negative": (self.points < 0).mean(0),
                "p_dnf": np.r_[1 - self.classified.mean(0), pad],
                "avg_quali": np.r_[self.quali_position.mean(0), pad],
                "avg_grid": np.r_[self.grid.mean(0), pad],
            }
        ).set_index("asset_id")


def simulate_weekend(
    cars: Field,
    race: Race,
    rules: Rules,
    *,
    n: int = 10_000,
    seed: int = 2027,
    overrides: Overrides | None = None,
    params: SimParams | None = None,
) -> WeekendResult:
    params = params or SimParams()
    overrides = overrides or Overrides()
    _check_ids(cars, overrides)
    race = overrides.apply(race)
    cars = learn_from_qualifying(blend_practice(cars, overrides), overrides, params.session_sd)
    # Same seed and round -> same luck, so two scenarios differ only by what you changed.
    rng = np.random.default_rng([seed, race.round])
    n_d, pairs = len(cars.drivers), cars.pairs
    if pairs.shape != (len(cars.constructors), 2):
        raise ValueError("Every constructor needs exactly two drivers")
    absent = np.array([d in overrides.inactive for d in cars.drivers])

    track = -cars.power_affinity[cars.team_of] * race.power_index
    form = _form(cars, params, n, rng)
    quali_pace = cars.quali_pace + track + form
    race_pace = cars.race_pace + track + form
    wet_q = rng.random(n) < race.rain_prob
    keep = rng.random(n) < params.wet_persistence
    wet_r = np.where(keep, wet_q, rng.random(n) < race.rain_prob)

    q = _qualifying(quali_pace, wet_q, absent, rules, params, rng)
    grid = _apply_penalties(q.position, cars, overrides)

    cats = score_qualifying(rules, q.position, q.no_time)
    run = _run_race(cars, race, race_pace, grid, wet_r, absent, params, rng, sprint=False)
    cats |= score_race(rules, grid, run.finish, run.classified, run.passes, run.fastest_lap, run.dotd)
    if race.is_sprint:
        wet_s = np.where(rng.random(n) < params.wet_persistence, wet_q, rng.random(n) < race.rain_prob)
        shootout = _qualifying(quali_pace, wet_s, absent, rules, params, rng)
        s = _run_race(cars, race, race_pace, shootout.position, wet_s, absent, params, rng, sprint=True)
        cats |= score_race(rules, shootout.position, s.finish, s.classified, s.passes, s.fastest_lap, sprint=True)
    stops = _fastest_stops(cars, race, run.classified, params, rng)
    con_cats = score_constructors(
        rules, cats, pairs, reached_q2=q.reached_q2, reached_q3=q.reached_q3, fastest_stop=stops
    )

    names = list(dict.fromkeys([*cats, *con_cats]))
    zero_d, zero_c = np.zeros(n_d), np.zeros(len(cars.constructors))
    return WeekendResult(
        race=race,
        assets=cars.assets,
        points=np.hstack([total(cats), total(con_cats)]).astype(np.float32),
        points_no_negative=np.hstack([total_no_negative(cats), total_no_negative(con_cats)]).astype(np.float32),
        race_points=np.hstack([total(cats, "r"), total(con_cats, "rp")]).astype(np.float32),
        grid=grid,
        quali_position=q.position,
        finish=run.finish,
        classified=run.classified,
        pairs=pairs,
        categories={
            k: np.r_[
                cats[k].mean(0) if k in cats else zero_d,
                con_cats[k].mean(0) if k in con_cats else zero_c,
            ]
            for k in names
        },
    )


# ---------------------------------------------------------------------------- pieces


@dataclass
class _Quali:
    position: np.ndarray
    no_time: np.ndarray
    reached_q2: np.ndarray
    reached_q3: np.ndarray


@dataclass
class _Run:
    finish: np.ndarray
    classified: np.ndarray
    passes: np.ndarray
    fastest_lap: np.ndarray
    dotd: np.ndarray


def _check_ids(cars: Field, o: Overrides) -> None:
    named = {*o.grid_penalties, *o.short_run_pct, *o.long_run_pct, *o.known_grid, *o.quali_gap_pct, *o.inactive}
    unknown = named - set(cars.drivers)
    if unknown:
        raise ValueError(f"Unknown driver(s) in overrides: {', '.join(sorted(unknown))}")


def _form(cars: Field, p: SimParams, n: int, rng) -> np.ndarray:
    """Pace error shared by all sessions: part car (common to team-mates), part driver."""
    car = rng.standard_normal((n, len(cars.constructors)))[:, cars.team_of]
    own = rng.standard_normal((n, len(cars.drivers)))
    return cars.pace_sd * (np.sqrt(1 - p.driver_share) * car + np.sqrt(p.driver_share) * own)


def rank(values: np.ndarray) -> np.ndarray:
    """1-based rank along the last axis, smallest first."""
    order = np.argsort(values, axis=-1, kind="stable")
    out = np.empty_like(order)
    np.put_along_axis(out, order, np.arange(1, values.shape[-1] + 1), axis=-1)
    return out


def _qualifying(pace, wet, absent, rules: Rules, p: SimParams, rng) -> _Quali:
    n, n_d = pace.shape
    scale = p.session_sd * np.where(wet, p.wet_quali_mult, 1.0)[:, None]
    miss = np.where(wet, p.no_time_wet_prob, p.no_time_prob)[:, None]
    no_time = (rng.random((n, n_d)) < miss) | absent
    # A car with no time is out in Q1, behind everyone who set one; absentees are last.
    behind = np.where(no_time, 1e3, 0.0) + np.where(absent, 1e3, 0.0)
    position = rank(pace + scale * rng.standard_normal((n, n_d)) + behind)
    reached_q2 = (position <= rules.q2_size) & ~no_time
    for size in (rules.q2_size, rules.q3_size):
        again = pace + scale * rng.standard_normal((n, n_d))
        inside = position <= size
        # Eliminated cars keep their place; the rest are re-ranked among themselves.
        position = np.where(inside, rank(np.where(inside, again, np.inf)), position)
        if size == rules.q2_size:
            reached_q3 = (position <= rules.q3_size) & reached_q2
    return _Quali(position, no_time, reached_q2, reached_q3)


def _apply_penalties(position, cars: Field, o: Overrides) -> np.ndarray:
    if o.known_grid:
        missing = set(cars.drivers) - set(o.known_grid)
        if missing:
            raise ValueError(f"The grid is missing {', '.join(sorted(missing))}")
        return np.broadcast_to(rank(np.array([float(o.known_grid[d]) for d in cars.drivers])), position.shape)
    if not o.grid_penalties:
        return position
    key = position.astype(float).copy()
    for driver, drop in o.grid_penalties.items():
        i = cars.drivers.index(driver)
        if drop == PIT_LANE:
            key[:, i] += 2000
        elif drop >= len(cars.drivers):
            key[:, i] += 1000
        elif drop > 0:
            key[:, i] += drop + 0.5  # the cars in between move up first
    return rank(key)


def _run_race(cars, race: Race, pace, grid, wet, absent, p: SimParams, rng, *, sprint: bool) -> _Run:
    n, n_d = pace.shape
    km = race.sprint_laps * race.lap_km if sprint else race.race_laps * race.lap_km
    share = km / REFERENCE_KM

    survive_mech = (1 - np.clip(cars.mech_dnf[cars.team_of], 0, 0.95)) ** share
    hazard = cars.driver_dnf * race.dnf_mult * np.where(wet, p.wet_dnf_mult, 1.0)[:, None]
    # Accidents cluster at the start, so a Sprint has more than its share by distance.
    survive_crash = (1 - np.clip(hazard, 0, 0.95)) ** (share**0.7)
    out = (rng.random((n, n_d)) > survive_mech * survive_crash) | absent

    seconds = p.race_seconds * share * p.race_compression
    noise = p.race_noise_s * np.sqrt(share) * np.where(wet, p.wet_race_mult, 1.0)[:, None]
    launch = grid + p.start_noise * rng.standard_normal((n, n_d))
    slot = p.grid_cost_s * race.track_position * np.where(wet, 0.7, 1.0)[:, None]
    # Traffic matters less the longer there is to clear it.
    slot = slot * np.sqrt(share)
    sc = rng.random(n) < race.safety_car_prob * (share**0.5)
    squeeze = np.where(sc, p.sc_compression, 1.0)[:, None]
    base = pace / 100 * seconds + slot * launch
    time = base * squeeze + noise * rng.standard_normal((n, n_d))
    finish = rank(np.where(out, 1e6 + rng.random((n, n_d)), time))

    gained = np.maximum(grid - finish, 0)
    rate = (p.pass_base + p.pass_per_place * gained) * race.overtaking * cars.overtaking
    rate = rate * (p.sprint_pass_share if sprint else 1.0) * np.where(out, 0.45, 1.0)
    passes = rng.poisson(rng.gamma(p.pass_dispersion, rate / p.pass_dispersion))
    passes = np.where(absent, 0, passes)

    # Fastest lap: quick cars, with a lottery for who has clear air and fresh tyres.
    pick = -pace / 0.22 + rng.gumbel(size=(n, n_d))
    fastest = _one_hot(np.where(out, -np.inf, pick))
    dotd = np.zeros((n, n_d), bool)
    if not sprint:
        merit = np.where(finish == 1, 1.6, 0) + np.where(finish <= 3, 0.8, 0) + 0.16 * gained
        vote = (np.log(cars.popularity) + merit) / p.dotd_temperature + rng.gumbel(size=(n, n_d))
        dotd = _one_hot(np.where(out, -np.inf, vote))
    return _Run(finish, ~out, passes, fastest, dotd)


def _one_hot(score: np.ndarray) -> np.ndarray:
    hot = np.zeros(score.shape, bool)
    hot[np.arange(len(score)), score.argmax(-1)] = True
    return hot & np.isfinite(score)


def _fastest_stops(cars: Field, race: Race, classified, p: SimParams, rng) -> np.ndarray:
    """Each team's quickest stop, in seconds; NaN if neither car stopped."""
    n, n_c, most = len(classified), len(cars.constructors), 3
    shape = (n, n_c, 2, most)
    normal = cars.pit_median[:, None, None] * np.exp(cars.pit_sigma[:, None, None] * rng.standard_normal(shape))
    fumble = rng.random(shape) < cars.pit_slow[:, None, None]
    times = normal + np.where(fumble, rng.exponential(2.5, shape), 0.0)
    count = 1 + (rng.random((n, n_c, 2)) < race.pit_stops - 1) + (rng.random((n, n_c, 2)) < 0.08)
    # A retirement comes before the first stop about half the time.
    gone = ~classified[:, cars.pairs] & (rng.random((n, n_c, 2)) < 0.5)
    count = np.where(gone, 0, count)
    made = np.arange(most) < count[..., None]
    best = np.where(made, times, np.inf).min((-1, -2))
    return np.where(np.isinf(best), np.nan, best)
