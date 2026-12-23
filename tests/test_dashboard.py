"""The dashboard's tables, and a run through the real app with Streamlit's test harness."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard import logic
from engine.pricing import price_step
from engine.transfers import CHIPS
from simulator.field import BACK_OF_GRID, PIT_LANE
from state.team import TeamStore

APP = str(Path(__file__).parent.parent / "dashboard" / "app.py")
C = logic.WEEKEND_COLUMNS


def read(table, **kw):
    return logic.read_weekend(table, **{"rain": 0.2, "safety_car": 0.5, "lap_s": 90.0, "practice_weight": 0.5, **kw})


def test_untouched_weekend_table_overrides_nothing(dataset):
    o = read(logic.blank_weekend(dataset))
    assert not (o.grid_penalties or o.short_run_pct or o.long_run_pct or o.inactive)
    assert (o.rain_prob, o.safety_car_prob) == (0.2, 0.5)


def test_weekend_table_becomes_overrides(dataset):
    table = logic.blank_weekend(dataset)
    table.loc[0, C["drop"]] = 5
    table.loc[1, C["back"]] = True
    table.loc[2, [C["pit"], C["back"]]] = True
    table.loc[3, C["short"]] = 0.45
    table.loc[4, C["long"]] = 0.0
    table.loc[5, C["out"]] = True
    ids = dataset.drivers["driver_id"]
    o = read(table)
    assert o.grid_penalties == {ids[0]: 5, ids[1]: BACK_OF_GRID, ids[2]: PIT_LANE}
    assert o.short_run_pct == {ids[3]: pytest.approx(0.5)} and o.long_run_pct == {ids[4]: 0.0}
    assert o.inactive == {ids[5]}


def test_practice_fills_the_pace_columns(dataset):
    practice = pd.DataFrame({"driver_id": ["VER"], "laps": [20], "short_run_pct": [1.0], "long_run_pct": [np.nan]})
    row = logic.with_practice(logic.blank_weekend(dataset), practice, 90.0).set_index(C["driver"]).loc["VER"]
    assert row[C["short"]] == pytest.approx(0.9) and math.isnan(row[C["long"]])


def test_plans_table(engine, outlook, demo_team, settings):
    rec = engine.recommend(outlook, demo_team, settings)
    table = logic.plans_table(rec)
    assert len(table) == 5 and table["Value"].is_monotonic_decreasing
    hold = table.set_index("Plan").loc["Hold"]
    assert hold["Hit"] == 0 and hold["In"] == "-" and math.isnan(hold["Beats hold"])
    assert table.set_index("Plan").loc["4 transfers", "Hit"] == -20
    assert "Verdict" not in logic.chips_now_table(rec, planned=False)
    assert set(logic.chips_now_table(rec, planned=True)["Verdict"]) <= {"Play it", "Keep it"}


def test_forecast_points_for_a_rise_is_right(engine, dataset, outlook, demo_team):
    table = logic.forecast_table(dataset, engine.rules, outlook, outlook.weekends[0], demo_team).set_index("Asset")
    assert table["In team"].sum() == 7
    history = dataset.points_history(4)
    for i, asset in enumerate(outlook.assets):
        need = table.loc[asset, "Points for a rise"]
        price = outlook.price[0, i]
        assert price_step(engine.rules, price, (history[:, i].sum() + need) / 3) > 0
        assert price_step(engine.rules, price, (history[:, i].sum() + need - 1) / 3) < 0


# --------------------------------------------------------------------------- the app


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("F1E_DB", str(tmp_path / "team.sqlite"))
    monkeypatch.setenv("F1E_SIMS", "300")
    return AppTest.from_file(APP, default_timeout=120), TeamStore(tmp_path / "team.sqlite")


def click(at, label):
    next(b for b in at.button if b.label == label).click()
    at.run()
    assert not at.exception, at.exception
    return at


def slider(at, label, value):
    next(s for s in at.slider if s.label == label).set_value(value)


def test_demo_team_to_commit_and_undo(app):
    at, store = app
    at.run()
    assert not at.exception
    click(at, "Load demo team")
    before = store.load()
    slider(at, "Plan ahead (rounds)", 2)
    slider(at, "Most transfers to consider", 3)
    click(at, "Work out transfers")
    assert any("Plan" in d.value.columns for d in at.dataframe)
    slider(at, "Chance of a wet race", 90)
    at.run()
    assert any("Inputs have changed" in w.value for w in at.warning)

    click(at, "Commit this team")
    after = store.load()
    assert after.round == before.round + 1 and len(store.history()) == 1
    assert any("latest prices are for round 4" in w.value for w in at.warning)
    click(at, "Undo round 4")
    assert store.load() == before


def test_first_team_from_nothing(app):
    at, store = app
    at.run()
    click(at, "Pick my first team")
    assert store.load().first_race and store.load().bank == 100
    slider(at, "Plan ahead (rounds)", 1)
    click(at, "Work out transfers")
    assert any(s.value.startswith("New team") for s in at.subheader)
    click(at, "Commit this team")
    team = store.load()
    assert len(team.holdings) == 7 and team.round == 2 and team.free_transfers == 2 and team.bank >= 0


def test_team_saved_by_hand(app):
    at, store = app
    at.run()
    click(at, "Load demo team")
    chips = next(m for m in at.multiselect if m.label == "Chips already used")
    chips.set_value([CHIPS[0]])
    click(at, "Save team")
    assert store.load().chips_used == {CHIPS[0]: 0}
    drivers = next(m for m in at.multiselect if m.label == "Drivers (5)")
    drivers.set_value(drivers.value[:4])
    click(at, "Save team")
    assert any("5 drivers and 2 constructors" in e.value for e in at.error)


def test_season_over(app, demo_team):
    from dataclasses import replace

    at, store = app
    store.save(replace(demo_team, round=25))
    at.run()
    assert not at.exception and any("season is over" in i.value for i in at.info)
