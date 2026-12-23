"""Reading, checking and caching data, with the network replaced by canned answers."""

import numpy as np
import pandas as pd
import pytest

from data import ingest
from data.cache import ParquetCache
from data.dataset import MOCK_DIR, load_dataset
from data.http import FetchError
from data.official_feed import OfficialFeed
from data.openf1_client import OpenF1Client
from data.practice import practice_pace
from data.schemas import CALENDAR, PRICES, TESTING, SchemaError, validate
from scripts.make_mock_data import tables


class FakeHttp:
    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def get(self, path, params=None, **kw):
        self.calls.append(path)
        return self.answers.get(path)


# --------------------------------------------------------------------------- schemas


def prices(**changes):
    return pd.DataFrame(
        {"round": [1, 1], "asset_id": ["VER", "HAM"], "price": [28.0, 20.0], "points": [np.nan, 12]} | changes
    )


def test_valid_prices_pass_and_points_are_optional():
    assert len(validate(prices(), PRICES, "p")) == 2
    assert validate(prices().drop(columns="points"), PRICES, "p")["points"].isna().all()


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"price": [28.0, "x"]}, "'price' is not a number on line 3"),
        ({"price": [28.0, None]}, "'price' is blank on line 3"),
        ({"price": [280.0, 20]}, "between 1 and 60 \\(line 2\\)"),
        ({"asset_id": ["VER", "VER"]}, "duplicate round/asset_id on line 3"),
        ({"round": [1.5, 1]}, "whole number"),
    ],
)
def test_bad_prices_say_what_and_where(changes, message):
    with pytest.raises(SchemaError, match=message):
        validate(prices(**changes), PRICES, "p")


def test_missing_column_is_named():
    with pytest.raises(SchemaError, match="'price' is missing"):
        validate(prices().drop(columns="price"), PRICES, "p")


@pytest.mark.parametrize("text, value", [("yes", True), ("0", False), ("TRUE", True), (1.0, True), ("n", False)])
def test_sprint_flag_accepts_common_spellings(text, value):
    row = pd.read_csv(MOCK_DIR / "calendar.csv", comment="#").head(1).astype({"is_sprint": object})
    row.loc[0, "is_sprint"] = text
    assert validate(row, CALENDAR, "c")["is_sprint"][0] == value


def test_testing_schema_allows_a_missing_long_run():
    row = {"driver_id": ["VER"], "session": ["d1"], "laps": [80], "reference_lap_s": [92.4], "short_run_gap_s": [0.1]}
    assert validate(pd.DataFrame(row), TESTING, "t")["long_run_gap_s"].isna().all()


# --------------------------------------------------------------------------- dataset


def test_mock_season_loads(dataset):
    assert dataset.is_mock and len(dataset.assets) == 33
    assert dataset.points_history(4).shape == (2, 33)
    assert dataset.points_history(1).shape == (0, 33)
    assert dataset.price_round(4) == dataset.price_round(9) == 4  # carries the latest list forward


def test_mock_files_are_what_the_script_writes(dataset):
    drivers, constructors, calendar = tables()
    pd.testing.assert_frame_equal(drivers, dataset.drivers, check_dtype=False)
    pd.testing.assert_frame_equal(constructors, dataset.constructors, check_dtype=False)
    assert calendar["is_sprint"].sum() == 10


def test_mock_season_says_it_is_synthetic():
    for path in MOCK_DIR.glob("*.csv"):
        assert path.read_text().startswith("# SYNTHETIC")


@pytest.fixture
def season(tmp_path, monkeypatch):
    folder = tmp_path / "season"
    monkeypatch.setattr(ingest, "SEASON_DIR", folder)
    ingest.init()
    return folder


def test_init_does_not_overwrite(season):
    with pytest.raises(SystemExit, match="already has files"):
        ingest.init()


def test_import_prices_adds_a_round(season, tmp_path):
    new = load_dataset(season).prices.query("round == 4").assign(round=5, price=lambda t: t.price + 0.2)
    new.to_csv(tmp_path / "new.csv", index=False)
    ingest.import_prices(tmp_path / "new.csv")
    data = load_dataset(season)
    assert data.price_round(5) == 5
    assert data.prices_for(5)["VER"] == pytest.approx(data.prices_for(4)["VER"] + 0.2)


def test_reimport_keeps_known_points(season):
    target = season / "prices.csv"
    old = load_dataset(season).prices.query("round == 3")
    merged = ingest.merge_prices(old.assign(points=np.nan), target)
    got = merged.query("round == 3").set_index("asset_id")["points"]
    assert got.to_dict() == old.set_index("asset_id")["points"].to_dict()


def test_bad_import_leaves_the_old_file(season, tmp_path):
    before = (season / "prices.csv").read_text()
    (tmp_path / "bad.csv").write_text("round,asset_id,price\n5,NOBODY,10\n")
    with pytest.raises(SchemaError, match="NOBODY"):
        ingest.import_prices(tmp_path / "bad.csv")
    assert (season / "prices.csv").read_text() == before


def test_import_testing(season, tmp_path):
    (tmp_path / "t.csv").write_text("driver_id,session,laps,reference_lap_s,short_run_gap_s\nVER,day 1,90,92.4,0\n")
    ingest.import_testing(tmp_path / "t.csv")
    assert len(load_dataset(season).testing) == 1


def test_three_drivers_in_a_team_is_refused(season):
    path = season / "drivers.csv"
    path.write_text(path.read_text().replace(",FER,", ",MER,", 1))
    with pytest.raises(SchemaError, match="exactly two drivers"):
        load_dataset(season)


# ----------------------------------------------------------------------------- cache


def test_cache_fetches_once(tmp_path):
    cache, calls = ParquetCache(tmp_path), []

    def fetch():
        calls.append(1)
        return pd.DataFrame({"a": [1, 2]}, index=[7, 8])

    first, second = cache.get("x/y", fetch), cache.get("x/y", fetch)
    assert len(calls) == 1 and first.equals(second) and cache.path("x/y").suffix == ".parquet"
    cache.get("x/y", fetch, refresh=True)
    cache.get("x/y", fetch, max_age_s=0)
    assert len(calls) == 3


def test_empty_answers_are_not_cached(tmp_path):
    cache = ParquetCache(tmp_path)
    assert cache.get("k", pd.DataFrame).empty and not cache.path("k").exists()


def test_cache_keys_stay_inside_the_folder(tmp_path):
    assert tmp_path in ParquetCache(tmp_path).path("../../etc/x y").resolve().parents


# --------------------------------------------------------------------------- clients

OPENF1 = {
    "sessions": [
        dict(
            session_key=9,
            location="Suzuka",
            country_name="Japan",
            circuit_short_name="Suzuka",
            session_name="Practice 2",
            is_cancelled=False,
        ),
    ],
    "drivers": [
        dict(driver_number=1, name_acronym="VER", team_name="Red Bull Racing"),
        dict(driver_number=44, name_acronym="HAM", team_name="Ferrari"),
    ],
    "laps": [dict(driver_number=1, lap_number=1, lap_duration=None, is_pit_out_lap=True)]
    + [dict(driver_number=1, lap_number=n, lap_duration=90.0, is_pit_out_lap=None) for n in range(2, 9)]
    + [dict(driver_number=44, lap_number=n, lap_duration=90.9, is_pit_out_lap=False) for n in range(1, 4)],
    "pit": [
        dict(driver_number=1, lap_number=20, stop_duration=2.1),
        dict(driver_number=44, lap_number=22, stop_duration=None),
    ],
    "session_result": [
        dict(
            driver_number=1,
            position=1,
            number_of_laps=50,
            duration=[88.0, 87.0],
            gap_to_leader=0,
            dnf=False,
            dns=False,
            dsq=None,
        ),
        dict(
            driver_number=44,
            position="RT",
            number_of_laps=0,
            duration=[88.4, None],
            gap_to_leader="+1 LAP",
            dnf=False,
            dns=False,
            dsq=False,
        ),
    ],
    "overtakes": [dict(overtaking_driver_number=44, overtaken_driver_number=1)] * 3,
}


@pytest.fixture
def openf1(tmp_path):
    return OpenF1Client(ParquetCache(tmp_path), FakeHttp(OPENF1))


def test_openf1_tables(openf1):
    key = openf1.session_key(2027, "japan", "practice 2")
    assert key == 9
    laps = openf1.laps(key)
    assert len(laps) == 11 and laps["is_out_lap"].sum() == 1 and set(laps["driver_id"]) == {"VER", "HAM"}
    assert openf1.pit_stops(key)["stop_s"].tolist()[0] == 2.1
    assert openf1.overtakes(key).to_dict() == {"HAM": 3}
    openf1.laps(key)
    assert openf1.http.calls.count("laps") == 1  # the second read came from parquet


def test_openf1_mixed_types_and_unflagged_qualifying_dsq(openf1):
    table = openf1.results(9).set_index("driver_id")
    assert table.loc["VER", "position"] == 1 and not table.loc["VER", "dsq"]
    assert pd.isna(table.loc["HAM", "position"]) and table.loc["HAM", "dsq"]


def test_openf1_unknown_session(openf1):
    with pytest.raises(FetchError, match="No 'Race' at 'Suzuka'"):
        openf1.session_key(2027, "Suzuka", "Race")


def test_openf1_no_rows(tmp_path):
    api = OpenF1Client(ParquetCache(tmp_path), FakeHttp({}))
    assert api.laps(1).empty and api.pit_stops(1).empty and api.overtakes(1).empty and api.results(1).empty


def item(**kw):
    base = dict(
        IsActive="1", PositionName="DRIVER", FUllName="Max Verstappen", DriverTLA="VER", TeamName="Red Bull Racing",
        Value=27.9, OldPlayerValue=27.6, GamedayPoints="31", NoNegativePoints="33",
        SessionWisePoints=[
            dict(sessiontype="Qualifying", points=9, nonegative_points=9),
            dict(sessiontype="Sprint Qualifying", points=4, nonegative_points=6),
            dict(sessiontype="Race", points=18, nonegative_points=18),
        ],
    )  # fmt: skip
    return base | kw


def feed_answers(season="2027"):
    team = item(
        PositionName="CONSTRUCTOR", FUllName="Ferrari", TeamName=None, GamedayPoints=None, SessionWisePoints=None
    )
    gone = item(IsActive="0", DriverTLA="OLD")
    return {
        "v2/schedule/raceday_en.json": {"Data": {"fixtures": [{"Season": season}]}},
        "drivers/3_en.json": {"Data": {"Value": [item(), team, gone]}},
    }


def test_official_feed(tmp_path):
    table = OfficialFeed(ParquetCache(tmp_path), FakeHttp(feed_answers())).round(2027, 3).set_index("asset_id")
    assert list(table.index) == ["VER", "FER"]
    ver = table.loc["VER"]
    assert (ver.price, ver.points, ver.quali_points, ver.sprint_points, ver.race_points) == (27.9, 31, 9, 4, 18)
    assert table.loc["FER", "points"] == 0 and table.loc["FER", "kind"] == "constructor"


def test_official_feed_refuses_another_season(tmp_path):
    with pytest.raises(FetchError, match="2026"):
        OfficialFeed(ParquetCache(tmp_path), FakeHttp(feed_answers("2026"))).round(2027, 3)


# -------------------------------------------------------------------------- practice


def test_practice_pace():
    def stint(driver, start, times):
        return pd.DataFrame(
            {
                "driver_id": driver,
                "lap_number": range(start, start + len(times)),
                "lap_time_s": times,
                "is_out_lap": False,
            }
        )

    laps = pd.concat(
        [
            stint("VER", 1, [90.0]), stint("VER", 10, [95.0] * 6),
            stint("HAM", 1, [90.9]), stint("HAM", 10, [94.0, 94.0, 97.9, 94.0, 94.0, 94.0]),  # one lap in traffic
            stint("ALB", 1, [91.8]), stint("ALB", 10, [94.5] * 3),  # too short to count
        ]
    )  # fmt: skip
    table = practice_pace(laps).set_index("driver_id")
    assert table["short_run_pct"].to_dict() == pytest.approx({"VER": 0, "HAM": 1.0, "ALB": 2.0})
    assert table.loc["HAM", "long_run_pct"] == 0
    assert table.loc["VER", "long_run_pct"] == pytest.approx(100 * (95 / 94 - 1), abs=1e-3)
    assert np.isnan(table.loc["ALB", "long_run_pct"])


def test_practice_pace_of_an_empty_session():
    assert practice_pace(
        pd.DataFrame(columns=["driver_id", "lap_number", "lap_time_s", "is_out_lap"]).astype({"is_out_lap": bool})
    ).empty
