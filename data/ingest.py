"""Get real data in.

python -m data.ingest init                                     # start data/season
python -m data.ingest prices --round 5                         # from the official feed
python -m data.ingest import-prices my_prices.csv              # or from your own CSV
python -m data.ingest import-testing my_testing.csv
python -m data.ingest practice --location Suzuka --session "Practice 2"
python -m data.ingest results                                  # every race so far, to learn pace
python -m data.ingest check-feed --round 5                     # has the official feed changed?
python -m data.ingest schedule                                 # check the calendar
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from data import schemas
from data.dataset import MOCK_DIR, SEASON_DIR, load_dataset
from data.http import FetchError
from data.schemas import SchemaError, validate


def _need_season() -> None:
    if not (SEASON_DIR / "prices.csv").exists():
        raise SystemExit("Run `python -m data.ingest init` first: it starts data/season for you")


def init(force: bool = False) -> None:
    """Copy the mock files as a template. The calendar is real; the rest is yours to replace."""
    if SEASON_DIR.exists() and any(SEASON_DIR.glob("*.csv")) and not force:
        raise SystemExit(f"{SEASON_DIR} already has files (use --force to overwrite them)")
    SEASON_DIR.mkdir(parents=True, exist_ok=True)
    for name in schemas.SCHEMAS:
        shutil.copy(MOCK_DIR / f"{name}.csv", SEASON_DIR / f"{name}.csv")
    print(f"Copied the synthetic files to {SEASON_DIR}. Replace prices.csv and testing_pace.csv with real ones.")


def merge_prices(new: pd.DataFrame, target: Path) -> pd.DataFrame:
    """Add rows to a price list; a new row replaces an old one for the same round and asset,
    except that a blank ``points`` never wipes out a known score."""
    new = validate(new, schemas.PRICES, "new prices")
    if target.exists():
        old = validate(pd.read_csv(target, comment="#"), schemas.PRICES, target.name)
        key = list(schemas.PRICES.key)
        both = new.merge(old[[*key, "points"]], on=key, how="left", suffixes=("", "_old"))
        new = new.assign(points=both["points"].fillna(both["points_old"]).to_numpy())
        new = pd.concat([old, new]).drop_duplicates(key, keep="last")
    return new.sort_values(["round", "asset_id"]).reset_index(drop=True)


def _write_checked(frame: pd.DataFrame, target: Path) -> None:
    """Write, reload the whole season, and put the old file back if it no longer adds up."""
    before = target.read_text() if target.exists() else None
    frame.to_csv(target, index=False)
    try:
        load_dataset(target.parent)
    except SchemaError:
        if before is None:
            target.unlink()
        else:
            target.write_text(before)
        raise


def import_prices(path: Path) -> None:
    _need_season()
    target = SEASON_DIR / "prices.csv"
    merged = merge_prices(pd.read_csv(path, comment="#"), target)
    _write_checked(merged, target)
    print(f"{target}: {len(merged)} rows, latest round {merged['round'].max()}")


def import_testing(path: Path) -> None:
    _need_season()
    frame = validate(pd.read_csv(path, comment="#"), schemas.TESTING, path.name)
    _write_checked(frame, SEASON_DIR / "testing_pace.csv")
    print(f"testing_pace.csv: {len(frame)} rows")


def fetch_prices(season: int, number: int) -> None:
    """This round's prices, and the points of every round before it, from the official feed."""
    from data.official_feed import OfficialFeed

    _need_season()
    feed, frames = OfficialFeed(), []
    for r in range(max(1, number - 2), number + 1):
        table = feed.round(season, r, refresh=True)[["round", "asset_id", "price", "points", "team"]]
        frames.append(table if r < number else table.assign(points=None))
    target = SEASON_DIR / "prices.csv"
    data = load_dataset(SEASON_DIR)
    known = set(data.assets)
    new = pd.concat(frames, ignore_index=True)
    strangers = sorted(set(new["asset_id"]) - known)
    if strangers:
        print(f"Skipped (not in drivers.csv / constructors.csv): {', '.join(strangers)}")
    _write_checked(merge_prices(new[new["asset_id"].isin(known)], target), target)
    for driver, was, now in moved_seats(data.drivers, frames[-1]):
        print(f"{driver} is now with {now}, not {was}: change constructor_id in drivers.csv")
    print(f"{target}: prices for round {number}, points up to round {number - 1}")


def moved_seats(drivers: pd.DataFrame, listed: pd.DataFrame) -> list[tuple[str, str, str]]:
    """Drivers the price list has in another team than ``drivers.csv``: (driver, old, new)."""
    now = dict(zip(listed["asset_id"], listed["team"], strict=True))
    pairs = zip(drivers["driver_id"], drivers["constructor_id"], strict=True)
    return [(d, c, now[d]) for d, c in pairs if d in now and now[d] != c]


def fetch_results(season: int) -> None:
    """Results, pace gaps and pit stops of every race run so far, from OpenF1."""
    from data.history import fetch

    _need_season()
    history = fetch(season, game=False)
    _write_checked(history.results, SEASON_DIR / "results.csv")
    _write_checked(history.stops, SEASON_DIR / "stops.csv")
    known = set(load_dataset(SEASON_DIR).assets)
    strangers = sorted((set(history.results["driver_id"]) | set(history.results["team"])) - known)
    if strangers:
        print(f"Not in drivers.csv / constructors.csv, so only used to judge their team: {', '.join(strangers)}")
    print(f"{SEASON_DIR}: {history.results['round'].max()} rounds. Forecasts now learn from them.")


def check_feed(season: int, number: int) -> None:
    from data.feed_check import news, problems
    from data.official_feed import CONSTRUCTOR_IDS, OfficialFeed

    payload = OfficialFeed().raw(season, number)
    wrong, new = problems(payload, CONSTRUCTOR_IDS), news(payload)
    for line in wrong:
        print(f"PROBLEM  {line}")
    for line in new:
        print(f"note     {line}")
    if wrong:
        raise SystemExit(
            "Prices from this feed would be refused. Use import-prices until data/official_feed.py is fixed."
        )
    print(f"The feed for round {number} can be read" + (" as it was in 2026." if not new else "."))


def fetch_practice(season: int, location: str, session: str) -> None:
    from data.practice import load_practice

    table = load_practice(season, location, session)
    if table.empty:
        raise SystemExit("No timed laps for that session yet")
    _need_season()
    target = SEASON_DIR / "practice.csv"
    table.to_csv(target, index=False)
    print(table.to_string(index=False))
    print(f"\nSaved to {target}. Load it on the dashboard's This weekend page.")


def check_schedule(season: int) -> None:
    from data.fastf1_client import FastF1Client

    live = FastF1Client().schedule(season).set_index("round")
    mine = load_dataset().calendar.set_index("round")
    if live.empty:
        raise SystemExit(f"FastF1 has no {season} schedule yet")
    for r in sorted(set(live.index) | set(mine.index)):
        a = f"{live.race_date[r]} sprint={bool(live.is_sprint[r])} {live.location[r]}" if r in live.index else "-"
        b = f"{mine.race_date[r]} sprint={bool(mine.is_sprint[r])} {mine.circuit[r]}" if r in mine.index else "-"
        same = a.rsplit(" ", 1)[0] == b.rsplit(" ", 1)[0] or a[:23] == b[:23]
        print(f"{r:>2}  {'ok ' if same else 'DIFF'}  calendar.csv: {b:<48} FastF1: {a}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season", type=int, default=2027)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init").add_argument("--force", action="store_true")
    sub.add_parser("prices").add_argument("--round", type=int, required=True)
    sub.add_parser("import-prices").add_argument("path", type=Path)
    sub.add_parser("import-testing").add_argument("path", type=Path)
    practice = sub.add_parser("practice")
    practice.add_argument("--location", required=True)
    practice.add_argument("--session", default="Practice 2")
    sub.add_parser("results")
    sub.add_parser("check-feed").add_argument("--round", type=int, required=True)
    sub.add_parser("schedule")
    args = parser.parse_args()
    try:
        match args.command:
            case "init":
                init(args.force)
            case "prices":
                fetch_prices(args.season, args.round)
            case "import-prices":
                import_prices(args.path)
            case "import-testing":
                import_testing(args.path)
            case "practice":
                fetch_practice(args.season, args.location, args.session)
            case "results":
                fetch_results(args.season)
            case "check-feed":
                check_feed(args.season, args.round)
            case "schedule":
                check_schedule(args.season)
    except (FetchError, SchemaError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
