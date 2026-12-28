"""What the simulator needs to know about the cars, the race and this weekend's overrides."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

PIT_LANE = -1  # a grid penalty meaning "starts from the pit lane"
BACK_OF_GRID = 99  # a grid penalty meaning "starts from the back"


@dataclass(frozen=True)
class Field:
    """The 22 cars as arrays. Pace is the % gap to the quickest car, so lower is better."""

    drivers: tuple[str, ...]
    constructors: tuple[str, ...]
    team_of: np.ndarray  # (D,) constructor index
    quali_pace: np.ndarray
    race_pace: np.ndarray
    pace_sd: np.ndarray  # how unsure we are of the pace itself
    overtaking: np.ndarray  # multiplier on passes made
    driver_dnf: np.ndarray  # driver-error retirement probability, per 305 km
    popularity: np.ndarray  # weight in the Driver of the Day vote
    mech_dnf: np.ndarray  # (C,) mechanical retirement probability, per 305 km
    pit_median: np.ndarray  # (C,) seconds
    pit_sigma: np.ndarray  # (C,) log-normal spread
    pit_slow: np.ndarray  # (C,) chance of a fumbled stop
    power_affinity: np.ndarray  # (C,) % pace gained at a pure power track

    @property
    def assets(self) -> tuple[str, ...]:
        return self.drivers + self.constructors

    @property
    def pairs(self) -> np.ndarray:
        return np.array([np.flatnonzero(self.team_of == c) for c in range(len(self.constructors))])

    @classmethod
    def from_frames(cls, drivers: pd.DataFrame, constructors: pd.DataFrame) -> Field:
        cons = tuple(constructors["constructor_id"])
        index = {c: i for i, c in enumerate(cons)}

        def d(col):
            return drivers[col].to_numpy(float)

        def c(col):
            return constructors[col].to_numpy(float)

        return cls(
            drivers=tuple(drivers["driver_id"]),
            constructors=cons,
            team_of=drivers["constructor_id"].map(index).to_numpy(int),
            quali_pace=d("quali_pace_pct"),
            race_pace=d("race_pace_pct"),
            pace_sd=d("pace_sd_pct"),
            overtaking=d("overtaking"),
            driver_dnf=d("driver_dnf_prob"),
            popularity=d("popularity"),
            mech_dnf=c("mech_dnf_prob"),
            pit_median=c("pit_median_s"),
            pit_sigma=c("pit_sigma"),
            pit_slow=c("pit_slow_prob"),
            power_affinity=c("power_affinity_pct"),
        )

    def with_pace(self, quali: np.ndarray, race: np.ndarray, sd: np.ndarray) -> Field:
        return replace(self, quali_pace=quali, race_pace=race, pace_sd=sd)

    def replace(self, **changes: Any) -> Field:
        return replace(self, **changes)


@dataclass(frozen=True)
class Race:
    """One round of the calendar."""

    round: int
    name: str
    is_sprint: bool
    race_km: float = 290.0
    sprint_km: float = 100.0
    lap_km: float = 5.3
    overtaking: float = 1.0  # passes relative to an average track
    track_position: float = 1.0  # what a grid slot is worth relative to an average track
    power_index: float = 0.0  # -1 all corners .. +1 all straights
    rain_prob: float = 0.1
    safety_car_prob: float = 0.45
    dnf_mult: float = 1.0
    pit_stops: float = 1.4  # average per car

    @classmethod
    def from_row(cls, row) -> Race:
        return cls(
            round=int(row["round"]),
            name=str(row["name"]),
            is_sprint=bool(row["is_sprint"]),
            race_km=float(row["race_km"]),
            sprint_km=float(row["sprint_km"]),
            lap_km=float(row["lap_km"]),
            overtaking=float(row["overtaking"]),
            track_position=float(row["track_position"]),
            power_index=float(row["power_index"]),
            rain_prob=float(row["rain_prob"]),
            safety_car_prob=float(row["safety_car_prob"]),
            dnf_mult=float(row["dnf_mult"]),
            pit_stops=float(row["pit_stops"]),
        )

    @property
    def race_laps(self) -> int:
        """The fewest laps that exceed the race distance."""
        return int(np.floor(self.race_km / self.lap_km)) + 1

    @property
    def sprint_laps(self) -> int:
        return int(np.floor(self.sprint_km / self.lap_km)) + 1


@dataclass(frozen=True)
class Overrides:
    """What you know about this weekend that the season-long numbers do not."""

    rain_prob: float | None = None
    safety_car_prob: float | None = None
    #: driver -> grid places lost, or BACK_OF_GRID / PIT_LANE
    grid_penalties: dict[str, int] = field(default_factory=dict)
    #: driver -> gap to the quickest car in practice, in % of lap time
    short_run_pct: dict[str, float] = field(default_factory=dict)
    long_run_pct: dict[str, float] = field(default_factory=dict)
    #: how far to trust practice over the season-long pace, 0..1
    practice_weight: float = 0.5
    #: driver -> starting slot, once qualifying is over. Give it for every car.
    known_grid: dict[str, int] = field(default_factory=dict)
    #: driver -> gap to the quickest car in this weekend's qualifying, in % of lap time
    quali_gap_pct: dict[str, float] = field(default_factory=dict)
    #: drivers not taking part (they still collect the not-classified penalties)
    inactive: frozenset[str] = frozenset()

    def apply(self, race: Race) -> Race:
        changes: dict[str, Any] = {}
        if self.rain_prob is not None:
            changes["rain_prob"] = float(np.clip(self.rain_prob, 0, 1))
        if self.safety_car_prob is not None:
            changes["safety_car_prob"] = float(np.clip(self.safety_car_prob, 0, 1))
        return replace(race, **changes) if changes else race
