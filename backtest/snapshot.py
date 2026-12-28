"""The season as it looked at one deadline, built from nothing later."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data.dataset import MOCK_DIR, Dataset
from data.history import History
from data.official_feed import CONSTRUCTOR_IDS
from data.schemas import CALENDAR, PRICES, validate

#: OpenF1's name for a venue -> the circuit name in calendar.csv, where they differ.
VENUES = {
    "Miami Gardens": "Miami", "Montréal": "Montreal", "Monte Carlo": "Monaco", "Marina Bay": "Singapore",
    "Yas Island": "Yas Marina",
}  # fmt: skip
#: Venues that are not on the 2027 calendar. Everything not given is an average track.
EXTRA_LAP_KM = {"Barcelona": 4.657, "Zandvoort": 4.259, "Kuala Lumpur": 5.543, "Imola": 4.909}
#: The spread of pace that prices are taken to stand for, in % of lap time (a typical season's).
PRICE_SPREAD = 0.8
START_SD = 0.45  # how unsure a pace read off a price is


def pace_from_prices(price: np.ndarray) -> np.ndarray:
    """A first guess at pace: the game prices drivers by how good it expects them to be."""
    score = -np.log(price)
    pace = PRICE_SPREAD * (score - score.mean()) / score.std()
    return pace - pace.min()


def calendar_for(history: History) -> pd.DataFrame:
    """The season's rounds with this repo's notes on each circuit."""
    known = validate(pd.read_csv(MOCK_DIR / "calendar.csv", comment="#"), CALENDAR, "calendar.csv").set_index("circuit")
    typical = dict(
        lap_km=5.3, overtaking=1.0, track_position=1.0, power_index=0.0, rain_prob=0.15, safety_car_prob=0.45,
        dnf_mult=1.0, pit_stops=1.4,
    )  # fmt: skip
    rows = []
    for _, race in history.rounds.iterrows():
        circuit = VENUES.get(race["location"], race["location"])
        notes = dict(typical)
        if circuit in known.index:
            notes = dict(zip(typical, known.loc[circuit, list(typical)].to_numpy(float).tolist(), strict=True))
        if circuit in EXTRA_LAP_KM:
            notes["lap_km"] = EXTRA_LAP_KM[circuit]
        rows.append(
            {
                "round": race["round"],
                "name": f"{race['location']} Grand Prix",
                "circuit": circuit,
                "country": "-",
                "race_date": race["race_date"],
                "is_sprint": race["is_sprint"],
                "race_km": 260.0 if circuit == "Monaco" else 305.0,
                "sprint_km": 100.0,
                **notes,
            }
        )
    return validate(pd.DataFrame(rows), CALENDAR, "calendar")


def snapshot(history: History, round_: int, *, source: Path = Path("replay")) -> Dataset:
    """What you could have known at the deadline of ``round_``: earlier results and scores,
    this round's prices and who is on sale. Starting pace comes from the prices of round 1."""
    past = history.before(round_)
    cars = set(CONSTRUCTOR_IDS.values())
    game = past.game
    listed = game[(game["round"] == round_) & ~game["asset_id"].isin(cars)]
    opening = game[~game["asset_id"].isin(cars)].sort_values("round").drop_duplicates(["asset_id", "team"])
    guess = opening.assign(pace=np.nan)
    first = guess["round"] == guess["round"].min()
    guess.loc[first, "pace"] = pace_from_prices(guess.loc[first, "price"].to_numpy(float))
    # Whoever joined later starts level with their car: the average of who opened the season in it.
    by_team = guess[first].groupby("team")["pace"].mean()
    guess["pace"] = guess["pace"].fillna(guess["team"].map(by_team))
    mine = listed.merge(guess[["asset_id", "team", "pace"]], on=["asset_id", "team"])
    drivers = pd.DataFrame(
        {
            "driver_id": mine["asset_id"],
            "name": mine["asset_id"],
            "constructor_id": mine["team"],
            "quali_pace_pct": mine["pace"],
            "race_pace_pct": mine["pace"],
            "pace_sd_pct": START_SD,
            "overtaking": 1.0,
            "driver_dnf_prob": 0.05,
            "popularity": 2.0,
        }
    )
    teams = sorted(set(mine["team"]))
    constructors = pd.DataFrame(
        {
            "constructor_id": teams,
            "name": teams,
            "mech_dnf_prob": 0.10,
            "pit_median_s": 2.6,
            "pit_sigma": 0.09,
            "pit_slow_prob": 0.15,
            "power_affinity_pct": 0.0,
        }
    )
    prices = game[["round", "asset_id", "price", "points", "team"]]
    # A driver who changes seat goes on sale as a new asset; the old one can only be sold.
    seat = dict(zip(mine["asset_id"], mine["team"], strict=True))
    left = ~prices["asset_id"].isin(cars) & (prices["team"] != prices["asset_id"].map(seat))
    prices = prices.assign(asset_id=prices["asset_id"].where(~left, prices["asset_id"] + "@" + prices["team"]))
    prices = validate(prices, PRICES, "prices")
    testing = pd.DataFrame(
        columns=["driver_id", "session", "laps", "reference_lap_s", "short_run_gap_s", "long_run_gap_s"]
    )
    return Dataset(drivers, constructors, calendar_for(history), prices, testing, source, past.results, past.stops)
