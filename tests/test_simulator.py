"""The race-weekend simulator: what must always hold, and that inputs push the right way."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from engine.rules import Rules
from scripts.calibrate import TARGETS, measure
from simulator.field import BACK_OF_GRID, PIT_LANE, Overrides
from simulator.pace import blend_practice, blend_testing, drift
from simulator.weekend import rank, simulate_weekend

R = Rules()


@pytest.fixture(scope="module")
def cars(engine):
    return engine.field


@pytest.fixture(scope="module")
def race(engine):
    return next(r for r in engine.races if not r.is_sprint)


@pytest.fixture(scope="module")
def sprint(engine):
    return next(r for r in engine.races if r.is_sprint)


@pytest.fixture(scope="module")
def base(cars, race):
    return simulate_weekend(cars, race, R, n=3000)


def at(w, asset):
    return w.assets.index(asset)


def test_calendar_has_ten_sprints_and_290_km_races(engine):
    assert len(engine.races) == 24 and sum(r.is_sprint for r in engine.races) == 10
    for r in engine.races:
        assert r.race_km == (260 if r.name.startswith("Monaco") else 290)
        # The distance is the fewest whole laps that exceed the target.
        assert r.race_km < r.race_laps * r.lap_km <= r.race_km + r.lap_km + 1e-9


def test_every_iteration_is_a_legal_weekend(base):
    places = np.arange(1, 23)
    for order in (base.grid, base.finish, base.quali_position):
        assert (np.sort(order, axis=1) == places).all()
    # Retired cars are behind every classified one.
    last_home = np.where(base.classified, base.finish, 0).max(1)
    assert (last_home == base.classified.sum(1)).all()


def test_same_seed_same_answer_and_different_seed_does_not(cars, race, base):
    assert (simulate_weekend(cars, race, R, n=3000).points == base.points).all()
    assert (simulate_weekend(cars, race, R, n=3000, seed=1).points != base.points).any()


def test_no_negative_never_scores_less(base):
    assert (base.points_no_negative >= base.points).all() and (base.points_no_negative >= 0).all()


def test_categories_add_up_to_xp(base):
    assert np.allclose(sum(base.categories.values()), base.xp, atol=0.01)


def test_summary_statistics(base):
    s = base.summary()
    assert s["xp"].to_numpy() == pytest.approx(base.points.mean(0), abs=1e-3)
    assert s["variance"].to_numpy() == pytest.approx(s["sd"].to_numpy() ** 2, rel=1e-3)
    assert (
        (s["cvar10"] <= s["p10"] + 1e-3).all() and (s["p10"] <= s["median"]).all() and (s["median"] <= s["p90"]).all()
    )
    assert s["p_dnf"][:22].between(0, 0.6).all() and s["p_dnf"][22:].isna().all()


def test_quicker_cars_score_more(cars, base):
    assert np.corrcoef(cars.race_pace, base.xp[:22])[0, 1] < -0.8


def test_sprint_weekends_score_more_and_are_the_only_ones_with_sprint_points(cars, sprint):
    with_sprint = simulate_weekend(cars, sprint, R, n=3000)
    without = simulate_weekend(cars, replace(sprint, is_sprint=False), R, n=3000)
    assert any(k.startswith("s_") for k in with_sprint.categories)
    assert not any(k.startswith("s_") for k in without.categories)
    assert with_sprint.xp.sum() > without.xp.sum()


def test_shorter_races_retire_fewer_cars(cars, race):
    short = simulate_weekend(cars, replace(race, race_km=150), R, n=6000)
    full = simulate_weekend(cars, replace(race, race_km=305), R, n=6000)
    assert short.classified.mean() > full.classified.mean() + 0.02


@pytest.mark.parametrize("drop", [5, 10])
def test_grid_drop(cars, race, base, drop):
    who = cars.drivers[0]
    w = simulate_weekend(cars, race, R, n=3000, overrides=Overrides(grid_penalties={who: drop}))
    assert (w.quali_position == base.quali_position).all()  # qualifying points are untouched
    expected = np.minimum(base.quali_position[:, 0] + drop, 22)
    assert (w.grid[:, 0] == expected).all()
    assert w.finish[:, 0].mean() > base.finish[:, 0].mean()


def test_back_of_grid_and_pit_lane_order(cars, race):
    a, b = cars.drivers[:2]
    w = simulate_weekend(cars, race, R, n=500, overrides=Overrides(grid_penalties={a: BACK_OF_GRID, b: PIT_LANE}))
    assert (w.grid[:, 0] == 21).all() and (w.grid[:, 1] == 22).all()


def test_rain_brings_more_retirements_and_a_looser_order(cars, race):
    dry = simulate_weekend(cars, race, R, n=6000, overrides=Overrides(rain_prob=0))
    wet = simulate_weekend(cars, race, R, n=6000, overrides=Overrides(rain_prob=1))
    assert wet.classified.mean() < dry.classified.mean() - 0.01
    best = int(np.argmin(cars.quali_pace))
    assert wet.quali_position[:, best].std() > dry.quali_position[:, best].std()


def test_inactive_driver_scores_every_penalty_and_nothing_else(cars, sprint):
    who = cars.drivers[3]
    w = simulate_weekend(cars, sprint, R, n=400, overrides=Overrides(inactive=frozenset({who})))
    assert (w.points[:, at(w, who)] == -35).all()


def test_unknown_driver_is_an_error(cars, race):
    with pytest.raises(ValueError, match="ZZZ"):
        simulate_weekend(cars, race, R, n=10, overrides=Overrides(grid_penalties={"ZZZ": 5}))


def test_constructor_never_gets_driver_of_the_day(base):
    assert base.categories["r_dotd"][22:].sum() == 0
    assert base.categories["r_dotd"][:22].sum() == pytest.approx(10)


def test_pit_points_follow_the_crew(cars, race):
    quick = replace(cars, pit_median=np.r_[1.9, cars.pit_median[1:]])
    w = simulate_weekend(quick, race, R, n=2000)
    base = simulate_weekend(cars, race, R, n=2000)
    assert w.categories["p_tier"][22] > base.categories["p_tier"][22] + 5


def test_simulator_stays_close_to_the_2026_season(cars, engine):
    got = measure([simulate_weekend(cars, r, R, n=800) for r in engine.races])
    for name, (target, slack) in TARGETS.items():
        assert got[name] == pytest.approx(target, abs=slack), name


def test_rank():
    assert rank(np.array([[3.0, 1.0, 2.0]])).tolist() == [[3, 1, 2]]


# ------------------------------------------------------------------------------ pace


def test_practice_weight_zero_changes_nothing(cars):
    o = Overrides(short_run_pct={cars.drivers[0]: 3.0}, practice_weight=0)
    assert blend_practice(cars, o) is cars


def test_practice_moves_pace_part_of_the_way(cars):
    last = int(np.argmax(cars.quali_pace))
    o = Overrides(short_run_pct={cars.drivers[last]: 0.0}, practice_weight=0.5)
    got = blend_practice(cars, o)
    assert got.quali_pace[last] == pytest.approx(cars.quali_pace[last] / 2)
    others = np.arange(22) != last
    assert (got.quali_pace[others] == cars.quali_pace[others]).all()


def test_two_midfield_gaps_do_not_make_one_of_them_the_quickest_car(cars):
    i, j = np.argsort(cars.quali_pace)[10:12]
    o = Overrides(short_run_pct={cars.drivers[i]: 0.0, cars.drivers[j]: 0.2}, practice_weight=1.0)
    got = blend_practice(cars, o).quali_pace
    assert got[[i, j]].mean() == pytest.approx(cars.quali_pace[[i, j]].mean())
    assert got[j] - got[i] == pytest.approx(0.2)


def test_better_practice_pace_scores_more(cars, race, base):
    last = cars.drivers[int(np.argmax(cars.race_pace))]
    w = simulate_weekend(cars, race, R, n=3000, overrides=Overrides(short_run_pct={last: 0.0}, practice_weight=1))
    assert w.xp[at(w, last)] > base.xp[at(base, last)] + 5


def test_testing_pulls_pace_and_narrows_uncertainty(cars):
    who = cars.drivers[-1]
    row = dict(driver_id=who, session="t", laps=150, reference_lap_s=90.0, short_run_gap_s=0.0, long_run_gap_s=np.nan)
    got = blend_testing(cars, pd.DataFrame([row]))
    gap = got.quali_pace[-1] - got.quali_pace[:-1].min()
    assert gap < cars.quali_pace[-1] - cars.quali_pace[:-1].min()
    assert got.pace_sd[-1] < cars.pace_sd[-1] and (got.pace_sd[:-1] == cars.pace_sd[:-1]).all()
    assert blend_testing(cars, None) is cars


def test_later_rounds_are_less_certain(cars):
    assert (drift(cars, 5).pace_sd > drift(cars, 1).pace_sd).all() and drift(cars, 0) is cars
