"""The replay: nothing from the future gets in, and the points are added up right."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from backtest.replay import STRATEGIES, Strategy, average_player, compare, replay, score, summarise
from backtest.snapshot import calendar_for, pace_from_prices, snapshot
from data.history import History, save
from engine.pipeline import Engine, Settings
from optimizer.horizon import WeekPlan

QUICK = Settings(horizon=1, price_weight=0.0)


@pytest.fixture(scope="module")
def history(dataset):
    """Five made-up rounds. LAW and HAD swap teams for round 4 and swap back for round 5."""
    rng = np.random.default_rng(3)
    drivers, cars = dataset.drivers, list(dataset.constructors["constructor_id"])
    names = drivers["driver_id"].to_numpy(str)
    price = dataset.prices_for(1)
    results, game, stops = [], [], []
    for r in range(1, 6):
        team = drivers.set_index("driver_id")["constructor_id"].to_dict()
        if r == 4:
            team |= {"LAW": "RBR", "HAD": "VRB"}
        gap = drivers["quali_pace_pct"].to_numpy(float) + rng.normal(0, 0.1, 22)
        order = gap.argsort().argsort() + 1.0
        results.append(
            pd.DataFrame(
                dict(round=r, driver_id=names, team=[team[d] for d in names], quali_position=order, grid=order,
                     finish=order, started=True, quali_gap_pct=gap - gap.min(), race_gap_pct=1.3 * (gap - gap.min()))
            )
        )  # fmt: skip
        points = dict(zip(names, (30 - 1.5 * order).round(), strict=True))
        points |= {c: sum(points[d] for d in names if team[d] == c) for c in cars}
        game.append(
            pd.DataFrame(
                [
                    dict(round=r, asset_id=a, team=team.get(a, a), price=price[a] + (1.0 if team.get(a) in ("RBR",) and a == "LAW" else 0),
                         points=points[a], points_no_negative=max(points[a], 0), race_points=points[a] / 2,
                         picked_pct=500 / 22 if a in team else 200 / 11, boosted_pct=100 / 22 if a in team else 0)
                    for a in (*names, *cars)
                ]
            )
        )  # fmt: skip
        stops.append(pd.DataFrame(dict(round=r, team=cars, driver_id="X", stop_s=2.5)))
    rounds = pd.DataFrame(
        dict(round=range(1, 6), location=["Suzuka", "Monte Carlo", "Atlantis", "Barcelona", "Monza"],
             race_date="2026-05-01", is_sprint=[False, False, True, False, False])
    )  # fmt: skip
    return History(*(pd.concat(x, ignore_index=True) for x in (results, stops, game)), rounds)


def tampered(history, from_round):
    """The same season with everything from ``from_round`` on replaced by nonsense, except
    what is public before the deadline: that round's prices and line-ups."""
    rng = np.random.default_rng(0)
    results, game, stops = history.results.copy(), history.game.copy(), history.stops.copy()
    late = results["round"] >= from_round
    for col in ("quali_gap_pct", "race_gap_pct", "grid", "finish"):
        results.loc[late, col] = rng.permutation(results.loc[late, col].to_numpy())
    results = results.drop(results.index[results["round"] > from_round])
    late = game["round"] >= from_round
    for col in ("points", "points_no_negative", "race_points", "picked_pct"):
        game.loc[late, col] = rng.normal(0, 50, late.sum())
    game.loc[game["round"] > from_round, "price"] = 33.0
    stops.loc[stops["round"] >= from_round, "stop_s"] = 9.0
    return History(results, stops, game, history.rounds)


@pytest.mark.parametrize("round_", [1, 3, 4])
def test_a_snapshot_cannot_see_the_future(history, round_):
    a, b = snapshot(history, round_), snapshot(tampered(history, round_), round_)
    for name in ("drivers", "constructors", "calendar", "prices", "results", "stops"):
        pd.testing.assert_frame_equal(getattr(a, name), getattr(b, name))
    settings = Settings(n_sims=300)
    x, y = (Engine(d).simulate(round_, settings=settings, weeks=1)[0].xp for d in (a, b))
    assert np.array_equal(x, y)


def test_decisions_do_not_depend_on_what_happens_next(history):
    a = replay(history, Strategy(QUICK), last=4, n_sims=300)
    b = replay(tampered(history, 3), Strategy(QUICK), last=3, n_sims=300)
    assert a["lineup"][:3].tolist() == b["lineup"].tolist() and a["boost"][:3].tolist() == b["boost"].tolist()
    assert a["points"][:2].tolist() == b["points"][:2].tolist() and a["points"][2] != b["points"][2]


def test_a_changed_seat_is_a_new_asset(history):
    data = snapshot(history, 4)
    assert data.drivers.set_index("driver_id").loc["LAW", "constructor_id"] == "RBR"
    i = data.assets.index("LAW")
    assert np.isnan(data.points_history(4, 2)[:, i]).all()
    assert data.last_price("LAW@VRB", 4) == snapshot(history, 3).prices_for(3)["LAW"]
    back = snapshot(history, 5)  # and home again: the old entry and its scores return
    assert np.isnan(back.points_history(5, 2)[1, i]) and not np.isnan(back.points_history(5, 2)[0, i])


def test_a_held_driver_who_moves_is_sold_and_replaced(history):
    """Holding means no choice, but losing a driver forces exactly one transfer."""
    probe = history.game.copy()
    probe.loc[probe["asset_id"].isin(["LAW", "HAD"]) & (probe["round"] == 1), "price"] = 5.0
    cheap = replace(history, game=probe)
    table = replay(cheap, Strategy(QUICK, hold=True), n_sims=300)
    held = [set(x.split()) for x in table["lineup"]]
    assert held[0] & {"LAW", "HAD"}, "the test needs one of them in the team"
    lost = len(held[0] & {"LAW", "HAD"})
    assert table["transfers"].tolist()[1:4] == [0, 0, lost]


def test_calendar_uses_what_is_known_about_each_circuit(history):
    table = calendar_for(history).set_index("circuit")
    assert table.loc["Monaco", "track_position"] > 2 and table.loc["Monaco", "race_km"] == 260
    assert table.loc["Atlantis", "overtaking"] == 1.0 and table.loc["Atlantis", "is_sprint"]
    assert table.loc["Barcelona", "lap_km"] == 4.657


def test_pace_from_prices_follows_price():
    pace = pace_from_prices(np.array([30.0, 20.0, 10.0, 5.0]))
    assert pace[0] == 0 and (np.diff(pace) > 0).all()


def week(**kw):
    team = ("A", "B", "C", "D", "E", "X", "Y")
    base = dict(
        round=1, lineup=team, scoring_lineup=team, buys=(), sells=(), boost="A", triple=None, chip=None,
        free_transfers=2, hits=0, bank=0.0, team_value=100.0, expected_points=0.0,
    )  # fmt: skip
    return WeekPlan(**{**base, **kw})


@pytest.mark.parametrize(
    ("plan", "total"),
    [
        (dict(), 10 - 5 + 20 + 1 + 2 + 30 + 4 + 10),
        (dict(hits=2), 72 - 20),
        (dict(chip="triple_boost", triple="C"), 72 + 40),
        (dict(chip="no_negative"), 72 + 5),
        (dict(chip="autopilot"), 72 + 10),  # C, not A, turns out to be the one to double
        (dict(chip="limitless", scoring_lineup=("A", "B", "C", "D", "E", "X", "Z")), 72 - 4 + 50),
    ],
)
def test_scoring_a_week(plan, total):
    points = pd.Series(dict(A=10, B=-5, C=20, D=1, E=2, X=30, Y=4, Z=50.0))
    table = pd.DataFrame({"points": points, "points_no_negative": points.clip(lower=0)})
    assert score(table, week(**plan), penalty=10, drivers="ABCDE") == total


def test_average_player(history):
    got = average_player(history)
    game = history.game[history.game["round"] == 1]
    people = game["boosted_pct"] > 0
    assert got[1] == pytest.approx(6 * game[people]["points"].mean() + 2 * game[~people]["points"].mean())


def test_final_fix_is_played_from_the_real_grid(history):
    """With only the last races left and one chip, the replay has to come out with legal swaps."""
    table = replay(history, Strategy(QUICK, chips=True), first=4, n_sims=300)
    assert len(table) == 2
    used = [c for c in table["chip"] if c]
    assert used and len(used) == len(set(used))


def test_comparison_end_to_end(history, tmp_path):
    save(history, tmp_path)
    names = ("engine, one race ahead", "last three scores", "pick once and hold")
    strategies = {name: replace(STRATEGIES[name], settings=QUICK) for name in names}
    runs = compare(tmp_path, [(1, 3), (3, 5)], strategies, n_sims=200)
    assert len(runs) == 3 * 2 * 3
    table = summarise(runs, history)
    assert table["points"].is_monotonic_decreasing and (table["worst_start"] <= table["best_start"]).all()
    assert table.loc["pick once and hold", "hits"] == 0
