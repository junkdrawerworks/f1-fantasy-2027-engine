"""Seasons the game's own prices are gone for, made playable: real results, invented prices.

    python -m backtest.past_seasons --seasons 2023 2024 2025     # about 15 minutes a season

Points are worked out from OpenF1's results with this repository's scoring rules (2026's), so
every season is played under one rulebook. What nobody recorded is left out for everyone:
pit stops (no stationary times before late 2024) and Driver of the Day. Overtakes are OpenF1's
count, scaled to how many of them the game accepted in 2026.

Prices are NOT the official ones. Drivers and teams are ranked on the season before, given
2026's opening price ladder in that order, and moved after each round by the engine's price
formula. Whoever takes over a seat costs what its last driver did. The files go to
``data/history/simulated/<season>``, never in with official ones.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from data.history import HISTORY_DIR, OLD_NAMES, History, held_races, round_results, save
from data.http import FetchError, JsonClient
from data.official_feed import CONSTRUCTOR_IDS
from data.openf1_client import OpenF1Client
from data.schemas import GAME, SchemaError
from engine.pricing import price_step
from engine.rules import Rules
from engine.scoring import score_constructors, score_qualifying, score_race, total, total_no_negative

SIMULATED_DIR = HISTORY_DIR / "simulated"
TEAM_IDS = {**OLD_NAMES, **CONSTRUCTOR_IDS}
#: The one rulebook, less what the old data cannot show.
NOT_RECORDED: dict[str, Any] = {"driver_of_the_day": 0, "pit_tiers": (), "pit_fastest_bonus": 0, "pit_record_bonus": 0}
#: Share of OpenF1's position swaps that the game counted as overtakes in 2026.
OVERTAKES_COUNTED = 0.42
#: Opening prices of the 2026 game, dearest first.
DRIVER_LADDER = (
    27.7, 27.4, 27.2, 25.5, 23.2, 22.8, 22.5, 15.1, 12.0, 11.8, 11.6, 10.0, 8.0, 7.4, 7.3, 6.8, 6.5, 6.4, 6.2, 6.2,
    6.0, 5.9,
)  # fmt: skip
TEAM_LADDER = (29.3, 28.9, 28.2, 23.3, 12.5, 12.0, 10.3, 7.4, 6.6, 6.3, 6.0)
OWN_RECORD = 0.75  # how much of a driver's rank is their own results, the rest being their new team's
SHOOTOUTS = ("Sprint Qualifying", "Sprint Shootout")
ERGAST_TEAMS = {
    "ferrari": "FER", "alphatauri": "VRB", "alpine": "ALP", "williams": "WIL", "mclaren": "MCL",
    "mercedes": "MER", "red_bull": "RBR", "alfa": "AUD", "aston_martin": "AMR", "haas": "HAA",
}  # fmt: skip


def rules_for(cars: int) -> Rules:
    """2026's rules for a grid of ``cars``: five drop out in Q1 with 20 cars, six with 22."""
    return replace(Rules(), **NOT_RECORDED, q1_size=cars, q2_size=(cars + 10) // 2)


# ------------------------------------------------------------------------------ points


def _team_of(api: OpenF1Client, key: int) -> pd.Series:
    table = api.drivers(key).dropna(subset=["driver_id"]).drop_duplicates("driver_id").set_index("driver_id")
    unknown = sorted(set(table["team"]) - set(TEAM_IDS))
    if unknown:
        raise FetchError(f"OpenF1 has a team this repo has no id for: {', '.join(unknown)}")
    return table["team"].map(TEAM_IDS)


def _result(api: OpenF1Client, key: int, entry: pd.Index) -> pd.DataFrame:
    """Position (99 if none), whether classified, whether disqualified, for everyone entered."""
    table = api.results(key).dropna(subset=["driver_id"]).drop_duplicates("driver_id").set_index("driver_id")
    out = table[["dns", "dsq"]].reindex(entry).fillna(False).astype(bool)
    place = table["position"].reindex(entry)
    return out.assign(classified=place.notna() & ~out["dns"] & ~out["dsq"], position=place.fillna(99).astype(int))


def _grid(api: OpenF1Client, key: int, entry: pd.Index, fallback: pd.Series) -> np.ndarray:
    """Grid slots 1..n. Anyone without one starts at the back."""
    table = api.starting_grid(key)
    slots = table.dropna().drop_duplicates("driver_id").set_index("driver_id")["position"] if len(table) else fallback
    return slots.reindex(entry).astype(float).fillna(99.0).rank(method="first").astype(int).to_numpy()


def _race(api: OpenF1Client, key: int, grid: np.ndarray, entry: pd.Index, rules: Rules, sprint: bool):
    seen = _result(api, key, entry)
    passes = (api.overtakes(key).reindex(entry).fillna(0) * OVERTAKES_COUNTED).round().to_numpy(float)
    laps = api.laps(key).dropna(subset=["driver_id", "lap_time_s"])
    laps = laps[laps["driver_id"].isin(entry[seen["classified"]])]
    quickest = laps.sort_values("lap_time_s", kind="stable")["driver_id"].head(1).tolist()
    points = score_race(
        rules, grid, seen["position"], seen["classified"], passes, entry.isin(quickest), dsq=seen["dsq"], sprint=sprint
    )  # fmt: skip
    return points, seen["dsq"].to_numpy()


def score_round(api: OpenF1Client, race: dict, rules: Rules, regulars: dict[str, list[str]]) -> pd.DataFrame:
    """What every driver and constructor scored: GAME's columns without a price.

    ``regulars`` is who drove for each team last, latest first. It fills the seat of a car
    that did not take part (both cars are always on sale); its driver scores nothing.
    """
    keys = race["keys"]
    here = _team_of(api, keys["Qualifying"])
    timed = api.results(keys["Qualifying"])["driver_id"].dropna()
    here = here[here.index.isin(timed)]
    late = _team_of(api, keys["Race"])
    team = pd.concat([here, late[~late.index.isin(here.index)]])
    team = team[team.groupby(team).cumcount() < 2]
    absent = []
    for name in sorted(set(TEAM_IDS.values())):
        have = list(team.index[team == name])
        if have and len(have) < 2:
            stand_in = next(d for d in regulars.get(name, []) if d not in team.index)
            team[stand_in] = name
            absent.append(stand_in)
    entry = team.index
    q = _result(api, keys["Qualifying"], entry)
    place = q["position"]
    cats = score_qualifying(rules, place, ~q["classified"] & ~q["dsq"], q["dsq"])
    grid = _grid(api, keys["Qualifying"], entry, place)
    points, race_dsq = _race(api, keys["Race"], grid, entry, rules, sprint=False)
    cats |= points
    sprint_dsq = None
    if "Sprint" in keys:
        shootout = next((keys[s] for s in SHOOTOUTS if s in keys), keys["Qualifying"])
        order = _result(api, shootout, entry)["position"]
        points, sprint_dsq = _race(api, keys["Sprint"], _grid(api, shootout, entry, order), entry, rules, sprint=True)
        cats |= points
    away = entry.isin(absent)
    cats = {k: np.where(away, 0.0, v) for k, v in cats.items()}
    teams = sorted(set(team))
    pairs = np.array([np.flatnonzero(team == t) for t in teams])
    cars = score_constructors(
        rules, cats, pairs, reached_q2=place <= rules.q2_size, reached_q3=place <= rules.q3_size,
        quali_dsq=q["dsq"], sprint_dsq=sprint_dsq, race_dsq=race_dsq,
    )  # fmt: skip

    def table(ids, team_ids, c) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "asset_id": ids,
                "team": team_ids,
                "points": total(c),
                "points_no_negative": total_no_negative(c),
                "race_points": total(c, "r"),
            }
        )

    out = pd.concat([table(entry, team.to_numpy(), cats), table(teams, teams, cars)], ignore_index=True)
    out.insert(0, "round", race["round"])
    return out


# ------------------------------------------------------------------------------ prices


def opening_prices(last_season: pd.DataFrame, entry: pd.Series) -> dict[str, float]:
    """$M for everyone in ``entry`` (driver -> team) and their teams, from the season before.

    Rank is by average finishing position. A driver's own record counts for less the fewer
    races it covers; a newcomer is as good as the car.
    """
    seen = last_season.dropna(subset=["finish"])
    by_team = seen.groupby("team")["finish"].mean()
    own = seen.groupby("driver_id")["finish"].agg(["mean", "count"])
    teams = sorted(set(entry))
    level = by_team.reindex(teams).fillna(by_team.max() + 1.0)  # a team that was not there
    weight = OWN_RECORD * (own["count"] / (own["count"] + 5.0)).reindex(entry.index).fillna(0.0)
    car = entry.map(level)
    driver = weight * own["mean"].reindex(entry.index).fillna(0.0) + (1 - weight) * car
    out: dict[str, float] = {}
    for expected, ladder in ((driver, DRIVER_LADDER), (level, TEAM_LADDER)):
        order = expected.sort_index().sort_values(kind="stable").index
        rungs = np.interp(np.linspace(0, 1, len(order)), np.linspace(0, 1, len(ladder)), ladder)
        out |= dict(zip(order, np.round(rungs, 1).tolist(), strict=True))
    return out


def price_season(scores: pd.DataFrame, opening: dict[str, float], rules: Rules) -> pd.DataFrame:
    """Add each round's price, using only the scores of the rounds before it."""
    price: dict[tuple[str, str], float] = {}
    drove: dict[str, set[str]] = {}
    rounds: list[pd.DataFrame] = []
    for number in sorted(scores["round"].unique()):
        now = scores[scores["round"] == number]
        seats = list(zip(now["asset_id"], now["team"], strict=True))
        for asset, team in seats:
            if (asset, team) in price:
                continue
            if not rounds:
                price[asset, team] = opening[asset]
                continue
            here = {a for a, t in seats if t == team and a != t}
            left = sorted(drove[team] - here) or sorted(drove[team])
            price[asset, team] = price[left[0], team]
        rounds.append(now.assign(price=[price[s] for s in seats]))
        for seat in seats:
            recent = [p for n, p in _with_rounds(rounds, seat) if n > number - rules.price_window]
            price[seat] = round(price[seat] + float(price_step(rules, price[seat], np.mean(recent))), 1)
        for team in {t for _, t in seats}:
            drove[team] = {a for a, t in seats if t == team and a != t}
    table = pd.concat(rounds, ignore_index=True)
    return table.assign(picked_pct=np.nan, boosted_pct=np.nan)[list(GAME.columns)]


def _with_rounds(rounds: list[pd.DataFrame], seat: tuple[str, str]) -> list[tuple[int, float]]:
    out = []
    for table in rounds[-3:]:
        row = table[(table["asset_id"] == seat[0]) & (table["team"] == seat[1])]
        out += list(zip(row["round"].astype(int), row["points"].astype(float), strict=True))
    return out


# ------------------------------------------------------------------------------- build


def results_2022(http: JsonClient | None = None) -> pd.DataFrame:
    """Finishing positions of 2022, which OpenF1 does not cover. Only 2023's opening prices use them."""
    http = http or JsonClient("https://api.jolpi.ca/ergast/f1", min_interval_s=1.0)
    rows = []
    for offset in range(0, 500, 100):
        page = http.get("2022/results.json", {"limit": 100, "offset": offset})
        for race in page["MRData"]["RaceTable"]["Races"]:
            for r in race["Results"]:
                done = r["positionText"].isdigit()
                rows.append(
                    {
                        "round": int(race["round"]),
                        "driver_id": r["Driver"]["code"],
                        "team": ERGAST_TEAMS[r["Constructor"]["constructorId"]],
                        "finish": float(r["position"]) if done else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def build(season: int, last_season: pd.DataFrame, api: OpenF1Client | None = None) -> tuple[History, Rules]:
    api = api or OpenF1Client()
    races = held_races(api, season)
    if not races:
        raise FetchError(f"OpenF1 has no finished races for {season}")
    results, stops, scores = [], [], []
    rules = rules_for(2 * len(set(_team_of(api, races[0]["keys"]["Race"]))))
    regulars: dict[str, list[str]] = {}
    for race in races:
        table, stop = round_results(api, race)
        results.append(table)
        stops.append(stop)
        score = score_round(api, race, rules, regulars)
        scores.append(score)
        for driver, team in zip(score["asset_id"], score["team"], strict=True):
            if driver != team:
                regulars[team] = [driver, *(d for d in regulars.get(team, []) if d != driver)]
        print(f"{season} round {race['round']:>2}  {race['location']}", flush=True)
    points = pd.concat(scores, ignore_index=True)
    first = points[(points["round"] == 1) & (points["asset_id"] != points["team"])]
    opening = opening_prices(last_season, first.set_index("asset_id")["team"])
    history = History(
        pd.concat(results, ignore_index=True),
        pd.concat(stops, ignore_index=True),
        price_season(points, opening, rules),
        pd.DataFrame(races).drop(columns="keys"),
    )
    return history, rules


def save_season(history: History, rules: Rules, folder: Path) -> None:
    save(history, folder)
    changed = {k: getattr(rules, k) for k in (*NOT_RECORDED, "q1_size", "q2_size")}
    text = yaml.safe_dump({k: list(v) if isinstance(v, tuple) else v for k, v in changed.items()})
    (folder / "rules.yaml").write_text("# Simulated prices; see backtest/past_seasons.py\n" + text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seasons", type=int, nargs="+", default=[2023, 2024, 2025])
    args = parser.parse_args()
    api = OpenF1Client()
    try:
        for season in sorted(args.seasons):
            before = SIMULATED_DIR / str(season - 1) / "results.csv"
            if season > 2023 and not before.exists():
                raise SystemExit(f"Build {season - 1} first: {season}'s opening prices come from its results")
            last = results_2022() if season == 2023 else pd.read_csv(before)
            save_season(*build(season, last, api), SIMULATED_DIR / str(season))
    except (FetchError, SchemaError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
