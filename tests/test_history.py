"""Season history from OpenF1 and the official feed, and the check on the feed's shape."""

import numpy as np
import pandas as pd
import pytest

from data import feed_check, ingest
from data.cache import ParquetCache
from data.dataset import load_dataset
from data.history import fetch, held_races, load_history, qualifying, save
from data.http import FetchError
from data.official_feed import CONSTRUCTOR_IDS, OfficialFeed
from data.openf1_client import OpenF1Client
from data.schemas import SchemaError

TEAMS = list(CONSTRUCTOR_IDS)
CODES = [f"D{i:02d}" for i in range(22)]


def session(key, meeting, name, start, **kw):
    base = dict(session_key=key, meeting_key=meeting, session_name=name, date_start=start, is_cancelled=False)
    return base | dict(location=f"Town {meeting}", country_name="X", circuit_short_name="Y") | kw


SESSIONS = [
    session(11, 1, "Qualifying", "2026-03-07T05:00:00+00:00"),
    session(12, 1, "Race", "2026-03-08T04:00:00+00:00"),
    session(21, 2, "Qualifying", "2026-03-14T05:00:00+00:00"),
    session(22, 2, "Race", "2026-03-15T04:00:00+00:00"),  # listed, never run: no results
    session(31, 3, "Qualifying", "2026-04-04T05:00:00+00:00"),
    session(30, 3, "Sprint", "2026-04-04T02:00:00+00:00"),
    session(32, 3, "Race", "2026-04-05T04:00:00+00:00"),
    session(41, 4, "Race", "2099-04-05T04:00:00+00:00"),
    session(51, 5, "Race", "2026-04-12T04:00:00+00:00", is_cancelled=True),
]


class FakeOpenF1:
    """22 cars, each 0.1% slower than the one before. Car 5 retires; car 6 never starts."""

    def get(self, endpoint, params=None):
        params = params or {}
        if endpoint == "sessions":
            return SESSIONS
        key = params["session_key"]
        if key not in (11, 12, 31, 32):
            return []
        cars = range(22)
        pace = [90 * (1 + i / 1000) for i in cars]
        match endpoint:
            case "drivers":
                return [dict(driver_number=i, name_acronym=CODES[i], team_name=TEAMS[i // 2]) for i in cars]
            case "session_result" if key in (11, 31):
                rows = []
                for i in cars:
                    best = [pace[i] + 1, pace[i] + 0.5 if i < 16 else None, pace[i] if i < 10 else None]
                    rows.append(dict(driver_number=i, position=i + 1, duration=best, number_of_laps=9))
                return [r | dict(dnf=False, dns=False, dsq=False) for r in rows]
            case "session_result":
                return [
                    dict(driver_number=i, position=None if i in (5, 6) else i + 1, duration=5000.0, number_of_laps=20,
                         dnf=i == 5, dns=i == 6, dsq=False)
                    for i in cars
                ]  # fmt: skip
            case "starting_grid":
                return [dict(driver_number=i, position=i + 1) for i in cars]
            case "laps":
                return [
                    dict(driver_number=i, lap_number=n, lap_duration=pace[i], is_pit_out_lap=False)
                    for i in cars if i != 6 for n in range(1, 21)
                ]  # fmt: skip
            case "pit":
                return [dict(driver_number=i, lap_number=9, stop_duration=2.5 if i else None) for i in range(4)]
        return []


def entry(name, kind="DRIVER", **kw):
    base = dict.fromkeys(feed_check.KNOWN, "0")
    return base | dict(
        IsActive="1", PositionName=kind, FUllName=name, DriverTLA=name, Value=10.0, OldPlayerValue=9.8,
        GamedayPoints="7", NoNegativePoints="9", SessionWisePoints=[], SelectedPercentage="20",
        CaptainSelectedPercentage="5",
    ) | kw  # fmt: skip


def feed_payload():
    people = [entry(c, TeamName=TEAMS[i // 2]) for i, c in enumerate(CODES)]
    return {"Data": {"Value": people + [entry(t, "CONSTRUCTOR", TeamName=t, Value=20.0) for t in TEAMS]}}


class FakeFeed:
    def __init__(self, payload=None, season="2026"):
        self.payload, self.season = payload or feed_payload(), season

    def get(self, path, params=None):
        return {"Data": {"fixtures": [{"Season": self.season}]}} if "schedule" in path else self.payload


@pytest.fixture
def api(tmp_path):
    return OpenF1Client(ParquetCache(tmp_path / "o"), FakeOpenF1())


@pytest.fixture
def feed(tmp_path):
    return OfficialFeed(ParquetCache(tmp_path / "f"), FakeFeed())


def test_only_races_that_were_run_count(api):
    races = held_races(api, 2026)
    assert [(r["round"], r["location"], r["is_sprint"]) for r in races] == [(1, "Town 1", False), (2, "Town 3", True)]


def test_history_from_both_sources(api, feed, tmp_path):
    save(fetch(2026, api=api, feed=feed), tmp_path / "h")
    h = load_history(tmp_path / "h")
    first = h.results[h.results["round"] == 1].set_index("driver_id")
    assert len(first) == 22 and first.loc["D03", "team"] == CONSTRUCTOR_IDS[TEAMS[1]]
    assert first.loc["D10", "quali_gap_pct"] == pytest.approx(1.0, abs=0.02)
    assert first.loc["D10", "race_gap_pct"] == pytest.approx(1.0, abs=0.02)
    assert np.isnan(first.loc["D05", "finish"]) and first.loc["D05", "started"]
    assert not first.loc["D06", "started"] and np.isnan(first.loc["D06", "race_gap_pct"])
    assert len(h.stops) == 6  # three timed stops in each of two rounds
    assert h.game.groupby("round")["asset_id"].nunique().tolist() == [33, 33]
    assert h.game["picked_pct"].eq(20).all() and h.game["boosted_pct"].eq(5).all()


def test_before_hides_the_round_itself(api, feed):
    past = fetch(2026, api=api, feed=feed).before(2)
    assert set(past.results["round"]) == {1} and set(past.stops["round"]) == {1}
    today = past.game[past.game["round"] == 2]
    assert len(today) == 33 and today["price"].notna().all()
    hidden = [c for c in today if "points" in c or "pct" in c]
    assert len(hidden) >= 5 and today[hidden].isna().all(axis=None)


def test_a_missing_history_says_how_to_get_it(tmp_path):
    with pytest.raises(SchemaError, match=r"python -m data\.history"):
        load_history(tmp_path)


def test_qualifying_is_found_by_the_race_date(api):
    grid, gaps = qualifying(api, 2026, "2026-04-05")
    assert grid["D00"] == 1 and grid["D21"] == 22
    assert gaps["D21"] == pytest.approx(2.1, abs=0.05)
    with pytest.raises(FetchError, match="no qualifying"):
        qualifying(api, 2026, "2026-06-01")


# ------------------------------------------------------------------ the feed's shape


def test_the_2026_shape_is_fine():
    assert feed_check.problems(feed_payload(), CONSTRUCTOR_IDS) == []
    assert feed_check.news(feed_payload()) == []


def broken(change):
    payload = feed_payload()
    change(payload["Data"]["Value"])
    return payload


def rename(rows):
    for r in rows:
        r["Price"] = r.pop("Value")


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"Data": {}}, "no list"),
        ({"Data": {"Value": []}}, "no list"),
        ([], "no list"),
        (broken(rename), "missing: Value"),
        (broken(lambda rows: rows[0].update(IsActive="0")), "21 drivers"),
        (broken(lambda rows: rows[0].update(DriverTLA="D01")), "called D01"),
        (broken(lambda rows: rows[-1].update(FUllName="Porsche")), "no id for: Porsche"),
        (broken(lambda rows: rows[0].update(Value=10_000_000)), "cannot be"),
        (broken(lambda rows: rows[0].update(GamedayPoints="n/a")), "not a number"),
        (broken(lambda rows: [r.update(PositionName="DRV") for r in rows[:22]]), "labelled"),
    ],
)
def test_a_changed_feed_is_refused(payload, message, tmp_path):
    assert message in "; ".join(feed_check.problems(payload, CONSTRUCTOR_IDS))
    if payload:
        with pytest.raises(FetchError, match="CSV"):
            OfficialFeed(ParquetCache(tmp_path), FakeFeed(payload)).round(2026, 1)


def test_harmless_changes_are_only_news():
    payload = feed_payload()
    for r in payload["Data"]["Value"]:
        r["WinProbability"] = 1
        del r["CountryName"]
    payload["Data"]["Value"][0]["SessionWisePoints"] = [dict(sessiontype="Sprint 2", points=1, nonegative_points=1)]
    assert feed_check.problems(payload, CONSTRUCTOR_IDS) == []
    text = " ".join(feed_check.news(payload))
    assert "WinProbability" in text and "CountryName" in text and "Sprint 2" in text


# ---------------------------------------------------------------- into data/season


@pytest.fixture
def season_dir(tmp_path, monkeypatch):
    folder = tmp_path / "season"
    monkeypatch.setattr(ingest, "SEASON_DIR", folder)
    ingest.init()
    return folder


def test_results_command_feeds_the_forecast(season_dir, dataset, monkeypatch, capsys):
    from data import history

    names = dataset.drivers[["driver_id", "constructor_id"]].to_numpy()
    results = pd.DataFrame(
        [
            dict(round=1, driver_id=d, team=t, quali_position=i + 1, grid=i + 1, finish=i + 1, started=True,
                 quali_gap_pct=i / 10, race_gap_pct=i / 8)
            for i, (d, t) in enumerate(names[::-1])
        ]
    )  # fmt: skip
    stops = pd.DataFrame({"round": [1], "team": ["MCL"], "driver_id": ["NOR"], "stop_s": [2.0]})
    done = history.History(results, stops, pd.DataFrame(), pd.DataFrame())
    monkeypatch.setattr(history, "fetch", lambda season, game: done)
    ingest.fetch_results(2027)
    data = load_dataset(season_dir)
    assert len(data.results) == 22 and len(data.stops) == 1
    assert "1 rounds" in capsys.readouterr().out

    from engine.pipeline import Engine

    engine = Engine(data)
    assert engine.field_at(1) is engine.field  # nothing had been run yet
    slow, quick = names[0][0], names[-1][0]  # the mock's best and worst, reversed by the result
    before, after = engine.field, engine.field_at(2)
    i, j = before.drivers.index(slow), before.drivers.index(quick)
    assert after.quali_pace[j] - after.quali_pace[i] < before.quali_pace[j] - before.quali_pace[i]


def test_points_from_an_old_seat_do_not_count(season_dir):
    path = season_dir / "prices.csv"
    prices = pd.read_csv(path, comment="#")
    ids = dict(pd.read_csv(season_dir / "drivers.csv", comment="#")[["driver_id", "constructor_id"]].to_numpy())
    prices["team"] = prices["asset_id"].map(ids)
    before = load_dataset(season_dir).points_history(4)
    column = list(ids).index("LAW")
    prices.loc[(prices["asset_id"] == "LAW") & (prices["round"] < 3), "team"] = "RBR"
    prices.to_csv(path, index=False)
    after = load_dataset(season_dir).points_history(4)
    assert np.isnan(after[0, column]) and after[1, column] == before[1, column]
    others = np.delete(after, column, axis=1)
    assert np.array_equal(others, np.delete(before, column, axis=1))


def test_a_missed_round_is_a_gap_not_a_shift(season_dir):
    path = season_dir / "prices.csv"
    prices = pd.read_csv(path, comment="#")
    prices.loc[prices["round"].eq(3), "points"] = np.nan
    prices.loc[prices["round"].eq(3) & prices["asset_id"].eq("VER"), "points"] = 30
    prices.to_csv(path, index=False)
    data = load_dataset(season_dir)
    history = data.points_history(4)
    ham, ver = data.assets.index("HAM"), data.assets.index("VER")
    assert history.shape == (2, 33) and np.isnan(history[1, ham]) and history[1, ver] == 30


def test_moved_seats_are_reported(dataset):
    listed = pd.DataFrame({"asset_id": ["LAW", "HAD", "MCL"], "team": ["RBR", "RBR", "MCL"]})
    assert ingest.moved_seats(dataset.drivers, listed) == [("LAW", "VRB", "RBR")]
