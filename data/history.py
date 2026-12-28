"""What happened in a season: results, pace, pit stops and the official game's prices and scores.

    python -m data.history --season 2026            # into data/history/2026
    python -m data.history --season 2025 --no-game  # results only

Two uses: replaying a past season (``backtest``) and learning this one's pace as it goes
(``python -m data.ingest results``). The files are yours, not the repository's: OpenF1 data is
CC BY-NC-SA 4.0 and the game's feed is undocumented, so they stay out of git.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from data.http import FetchError
from data.official_feed import CONSTRUCTOR_IDS, OfficialFeed
from data.openf1_client import OpenF1Client
from data.schemas import GAME, RESULTS, STOPS, SchemaError, validate
from modeling.observations import qualifying_gaps, race_gaps

HISTORY_DIR = Path(__file__).parent / "history"
#: Names OpenF1 has used for teams that are now called something else.
OLD_NAMES = {"Alfa Romeo": "AUD", "Kick Sauber": "AUD", "AlphaTauri": "VRB", "RB": "VRB"}


@dataclass(frozen=True)
class History:
    """One season. ``game`` is empty when only results were saved."""

    results: pd.DataFrame  # a row per driver per round
    stops: pd.DataFrame
    game: pd.DataFrame  # a row per asset per round: price, points, how many teams picked it
    rounds: pd.DataFrame  # round, location, race_date, is_sprint

    def before(self, round_: int) -> History:
        """Only what was known at the deadline of ``round_``: results of earlier rounds, and
        this round's prices without its scores."""
        price_only = self.game["round"] == round_
        scores = [c for c in self.game.columns if "points" in c or c.endswith("_pct")]
        listed = self.game[price_only].copy()
        listed[scores] = float("nan")
        return History(
            self.results[self.results["round"] < round_].reset_index(drop=True),
            self.stops[self.stops["round"] < round_].reset_index(drop=True),
            pd.concat([self.game[self.game["round"] < round_], listed], ignore_index=True),
            self.rounds,
        )


def load_history(folder: Path | str) -> History:
    folder = Path(folder)

    def read(name: str, schema) -> pd.DataFrame:
        path = folder / f"{name}.csv"
        if not path.exists():
            return pd.DataFrame(columns=list(schema.columns))
        return validate(pd.read_csv(path, comment="#"), schema, path.name)

    if not (folder / "results.csv").exists():
        raise SchemaError(f"No results.csv in {folder}. Fetch it with `python -m data.history --season ...`")
    rounds = pd.read_csv(folder / "rounds.csv")
    return History(read("results", RESULTS), read("stops", STOPS), read("game", GAME), rounds)


def held_races(api: OpenF1Client, season: int) -> list[dict]:
    """Races that took place, in order: round, location, date, and the key of each session."""
    table = api.sessions(season)
    if table.empty:
        return []
    table = table[~table["is_cancelled"].fillna(False).astype(bool)] if "is_cancelled" in table else table
    races = table[table["session_name"] == "Race"].sort_values("date_start")
    now = pd.Timestamp.now(tz="UTC")
    out: list[dict] = []
    for _, race in races.iterrows():
        if pd.Timestamp(race["date_start"]) > now or api.results(int(race["session_key"])).empty:
            continue  # still to come, or called off after it was listed
        rows = table[table["meeting_key"] == race["meeting_key"]]
        keys = dict(zip(rows["session_name"], rows["session_key"].astype(int), strict=True))
        out.append(
            {
                "round": len(out) + 1,
                "location": race["location"],
                "race_date": str(race["date_start"])[:10],
                "is_sprint": "Sprint" in keys,
                "keys": keys,
            }
        )
    return out


def round_results(api: OpenF1Client, race: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One round's results (with pace gaps) and pit stops."""
    quali_key, race_key = race["keys"]["Qualifying"], race["keys"]["Race"]
    names = api.drivers(race_key).set_index("driver_id")["team"]
    unknown = sorted(set(names) - set(CONSTRUCTOR_IDS) - set(OLD_NAMES))
    if unknown:
        raise FetchError(f"OpenF1 has a team this repo has no id for: {', '.join(unknown)}")
    team = names.map({**OLD_NAMES, **CONSTRUCTOR_IDS})
    quali = api.results(quali_key).dropna(subset=["driver_id"]).set_index("driver_id")
    result = api.results(race_key).dropna(subset=["driver_id"]).set_index("driver_id")
    slots = api.starting_grid(quali_key)
    grid = slots.set_index("driver_id")["position"] if len(slots) else pd.Series(dtype=float)
    stops = api.pit_stops(race_key)
    pace = race_gaps(api.laps(race_key), stops)
    gone = result["position"].isna() | result[["dns", "dsq"]].fillna(False).astype(bool).any(axis=1)
    table = pd.DataFrame({"team": team})
    table = table.assign(
        quali_position=quali["position"],
        grid=grid,
        finish=result["position"].where(~gone),
        started=~result["dns"].fillna(False).astype(bool),
        quali_gap_pct=qualifying_gaps(api.qualifying_times(quali_key)),
        race_gap_pct=pace["race_gap_pct"],
    ).dropna(subset=["started"])
    table = table.rename_axis("driver_id").reset_index()
    table.insert(0, "round", race["round"])
    stops = stops.dropna(subset=["stop_s"])
    stops = pd.DataFrame(
        {"round": race["round"], "team": stops["driver_id"].map(team), "driver_id": stops["driver_id"]}
    ).assign(stop_s=stops["stop_s"])
    return table.round({"quali_gap_pct": 3, "race_gap_pct": 3}), stops.dropna()


def qualifying(api: OpenF1Client, season: int, race_date: str) -> tuple[dict[str, int], dict[str, float]]:
    """The starting grid and each driver's qualifying gap (%), for the race on ``race_date``."""
    table = api.sessions(season, refresh=True)
    if table.empty:
        raise FetchError(f"OpenF1 lists no sessions for {season}")
    days = pd.to_datetime(table["date_start"], utc=True, format="ISO8601").dt.tz_localize(None).dt.normalize()
    near = (days - pd.Timestamp(race_date)).abs() <= pd.Timedelta(days=1)  # dates are local, times UTC
    race = table[near & (table["session_name"] == "Race")]
    session = table[table["meeting_key"].isin(race["meeting_key"]) & (table["session_name"] == "Qualifying")]
    if session.empty:
        raise FetchError(f"OpenF1 has no qualifying for the race on {race_date}")
    key = int(session.iloc[0]["session_key"])
    grid = api.starting_grid(key, refresh=True)
    if grid.empty:
        raise FetchError("OpenF1 has no starting grid yet. Enter it by hand, or try again later.")
    gaps = qualifying_gaps(api.qualifying_times(key, refresh=True)).dropna()
    slots = dict(zip(grid["driver_id"], grid["position"].astype(int), strict=True))
    return slots, {str(d): float(g) for d, g in gaps.items()}


def fetch(season: int, *, game: bool = True, api: OpenF1Client | None = None, feed: OfficialFeed | None = None):
    api, feed = api or OpenF1Client(), feed or OfficialFeed()
    results, stops, prices, races = [], [], [], held_races(api, season)
    if not races:
        raise FetchError(f"OpenF1 has no finished races for {season}")
    for race in races:
        table, stop = round_results(api, race)
        results.append(table)
        stops.append(stop)
        if game:
            prices.append(feed.round(season, race["round"])[list(GAME.columns)])
        print(f"round {race['round']:>2}  {race['location']}")
    empty = pd.DataFrame(columns=list(GAME.columns))
    return History(
        pd.concat(results, ignore_index=True),
        pd.concat(stops, ignore_index=True),
        pd.concat(prices, ignore_index=True) if prices else empty,
        pd.DataFrame(races).drop(columns="keys"),
    )


def save(history: History, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("results", "stops", "game", "rounds"):
        frame = getattr(history, name)
        if len(frame):
            frame.to_csv(folder / f"{name}.csv", index=False)
    load_history(folder)  # complain now rather than later


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--no-game", action="store_true", help="skip prices and scores")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    folder = args.out or HISTORY_DIR / str(args.season)
    try:
        save(fetch(args.season, game=not args.no_game), folder)
    except (FetchError, SchemaError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Saved to {folder}")


if __name__ == "__main__":
    main()
