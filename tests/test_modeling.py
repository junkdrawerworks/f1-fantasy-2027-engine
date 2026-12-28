"""Pace, reliability and pit crews learned from results."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from modeling.fit import learn, rate, start_ratings
from modeling.observations import qualifying_gaps, race_gaps, two_way
from modeling.ratings import RatingParams, Ratings
from modeling.reliability import update_retirements, update_stops

NO_STOPS = pd.DataFrame({"round": [], "team": [], "driver_id": [], "lap_number": [], "stop_s": []})


def season(field, truth_q, truth_r, rounds, rng, *, noise=0.2, teams=None):
    """Results of a made-up season in which the true pace is known."""
    rows: list[pd.DataFrame] = []
    team = teams or [field.constructors[c] for c in field.team_of]
    for r in rounds:
        q = truth_q + noise * rng.standard_normal(len(truth_q))
        g = RatingParams().race_scale * truth_r + noise * rng.standard_normal(len(truth_q))
        rows.append(
            pd.DataFrame(
                {
                    "round": r,
                    "driver_id": field.drivers,
                    "team": team,
                    "quali_position": q.argsort().argsort() + 1.0,
                    "grid": q.argsort().argsort() + 1.0,
                    "finish": g.argsort().argsort() + 1.0,
                    "started": True,
                    "quali_gap_pct": q - q.min(),
                    "race_gap_pct": g - g.min(),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------- observations


def test_two_way_recovers_pace_through_missing_and_odd_laps(rng):
    pace = np.linspace(0, 0.03, 12)
    laps = 90 * np.exp(pace[:, None] + 0.02 * np.sin(np.arange(50) / 8) + 0.002 * rng.standard_normal((12, 50)))
    laps[rng.random(laps.shape) < 0.2] = np.nan
    laps[3, 5:9] *= 1.2  # an incident
    laps[7, 25:] = np.nan  # retired at half distance
    found = two_way(laps)
    assert np.allclose(found - found[0], pace, atol=0.0015)


def test_two_way_leaves_a_driver_with_no_laps_blank():
    laps = np.array([[90.0, 91.0], [90.9, 91.9], [np.nan, np.nan]])
    assert np.isnan(two_way(laps)).tolist() == [False, False, True]


def test_qualifying_gap_allows_for_a_quickening_track():
    """C is out in Q1, when everybody was a second slower: they are 1% off A, not 2%."""
    laps = pd.DataFrame(
        {
            "q1": [91.0, 91.455, 91.91, np.nan],
            "q2": [90.0, 90.45, np.nan, np.nan],
            "q3": [89.0, 89.445, np.nan, np.nan],
        },
        index=["A", "B", "C", "D"],
    )
    gaps = qualifying_gaps(laps)
    assert gaps[["A", "B", "C"]].tolist() == pytest.approx([0, 0.5, 1.0], abs=0.01)
    assert np.isnan(gaps["D"])


def race_laps(gaps, n=40, slow=()):
    rows = []
    for driver, gap in gaps.items():
        for lap in range(1, n + 1):
            t = 90 * (1 + gap / 100) * (1 - 0.0004 * lap) * (1.4 if lap in slow else 1)
            rows.append((driver, lap, t + (8 if lap == 1 else 0), False))
    return pd.DataFrame(rows, columns=["driver_id", "lap_number", "lap_time_s", "is_out_lap"])


def test_race_gaps_skip_safety_cars_and_pit_laps():
    laps = race_laps({"A": 0, "B": 0.8, "C": 2.0}, slow=(20, 21, 22))
    laps.loc[(laps["driver_id"] == "B") & (laps["lap_number"] == 15), "lap_time_s"] += 20
    stops = pd.DataFrame({"driver_id": ["B"], "lap_number": [15], "stop_s": [2.4]})
    table = race_gaps(laps, stops)
    assert table["race_gap_pct"].to_dict() == pytest.approx({"A": 0, "B": 0.8, "C": 2.0}, abs=0.01)
    assert table.loc["A", "race_laps"] == 36  # lap 1 and three slow laps left out


def test_race_gaps_need_enough_laps():
    laps = race_laps({"A": 0, "B": 0.5})
    laps = laps[(laps["driver_id"] == "A") | (laps["lap_number"] < 6)]
    assert np.isnan(race_gaps(laps, NO_STOPS).loc["B", "race_gap_pct"])
    assert race_gaps(laps.iloc[:0], NO_STOPS).empty


# --------------------------------------------------------------------------- ratings


def test_ratings_find_the_true_pace(engine, rng):
    field = engine.field
    truth = rng.permutation(np.linspace(0, 3, len(field.drivers)))
    # Team-mates close together, as in life: the car is most of it.
    truth = np.array([truth[field.team_of == c].mean() for c in range(len(field.constructors))])[field.team_of]
    truth = truth + rng.normal(0, 0.2, len(truth))
    fitted = learn(field, season(field, truth, truth, range(1, 11), rng), NO_STOPS)
    assert np.corrcoef(fitted.quali_pace, truth)[0, 1] > 0.98
    assert np.corrcoef(fitted.race_pace, truth)[0, 1] > 0.98
    assert np.abs(fitted.quali_pace - (truth - truth.min())).max() < 0.45


def test_ratings_know_how_unsure_they_are(engine):
    """Across many made-up seasons drawn from the model, 80% ranges hold about 80% of the time."""
    p, inside = replace(RatingParams(), outlier=50.0), []
    rng = np.random.default_rng(5)
    teams = {f"T{i}": (0.0, p.car_start) for i in range(8)}
    drivers = {f"D{i}": (0.0, p.driver_start) for i in range(16)}
    names, cars = list(drivers), [f"T{i // 2}" for i in range(16)]
    for _ in range(60):
        ratings = Ratings.start(teams, drivers, p)
        n, m = len(teams), len(drivers)
        state = rng.multivariate_normal(ratings.mean, ratings.cov)
        for _ in range(5):
            step = ratings.ahead().cov - ratings.cov
            state = state + rng.normal(0, np.sqrt(np.diag(step)))
            ratings = ratings.ahead()
            own, car = rng.standard_normal(m), np.repeat(rng.standard_normal(n), 2)
            form = p.weekend_form * (np.sqrt(0.6) * own + np.sqrt(0.4) * car)
            q = ratings._rows(names, cars, 0, race=False) @ state + form + p.quali_noise * rng.standard_normal(m)
            r = ratings._rows(names, cars, 0, race=True) @ state + p.race_scale * form
            r = r + p.race_noise * rng.standard_normal(m)
            seen = pd.DataFrame({"driver": names, "team": cars, "quali_gap_pct": q, "race_gap_pct": r})
            ratings, _ = ratings.update(seen)
        h = ratings._rows(names, cars, 0, race=False)
        mean, cov = ratings.pace(names, cars)
        centre = np.eye(m) - 1 / m
        z = centre @ (h @ state - mean) / np.sqrt(np.diag(centre @ cov @ centre))
        inside.append(np.abs(z) < 1.2816)
    assert 0.76 < np.mean(inside) < 0.84


def test_a_driver_who_changes_team_takes_only_themselves(rng):
    """Two rounds in a car 2% quicker says a lot about the car and little about the driver."""
    p = RatingParams()
    ratings = Ratings.start({"FAST": (0, 1), "SLOW": (2, 1), "MID": (1, 1)}, params=p)
    before = pd.DataFrame(
        {"driver": list("abcdef"), "team": ["FAST", "FAST", "SLOW", "SLOW", "MID", "MID"]}
        | {"quali_gap_pct": [0, 0.1, 2.0, 2.4, 1.0, 1.1], "race_gap_pct": [0, 0.1, 2.6, 3.1, 1.3, 1.4]}
    )
    for _ in range(6):
        ratings, _ = ratings.ahead().update(before)
    moved, _ = ratings.pace(["a", "c", "d"], ["FAST", "FAST", "SLOW"])
    assert moved[1] - moved[0] < 0.4  # c in the quick car is close to a
    assert moved[2] - moved[1] > 1.5


def test_a_newcomer_starts_from_the_car():
    ratings = Ratings.start({"FAST": (0, 0.1), "SLOW": (2, 0.1)})
    pace, cov = ratings.pace(["new", "other"], ["FAST", "SLOW"])
    assert pace.tolist() == [0, 2]
    assert cov[0, 0] == pytest.approx(0.1**2 + ratings.params.driver_start**2)


def test_one_awful_result_barely_moves_a_rating(engine, rng):
    field = engine.field
    calm = season(field, field.quali_pace, field.race_pace, range(1, 7), rng)
    odd = calm.copy()
    odd.loc[(odd["round"] == 6) & (odd["driver_id"] == "VER"), ["quali_gap_pct", "race_gap_pct"]] = 9.0
    i = field.drivers.index("VER")
    a, b = learn(field, calm, NO_STOPS), learn(field, odd, NO_STOPS)
    assert 0 <= b.quali_pace[i] - a.quali_pace[i] < 0.5


def test_adding_drivers_keeps_everyone_elses_numbers():
    ratings = Ratings.start({"A": (0, 1), "B": (1, 1)}, {"x": (0.1, 0.2), "y": (0.3, 0.2)})
    ratings.mean[-2:] = [0.01, 0.02]  # x and y's race-only parts
    more = ratings.with_driver("z")
    teams = ["A", "B"]
    for race in (False, True):
        old, new = (r.pace(["x", "y"], teams, race=race) for r in (ratings, more))
        assert np.allclose(old[0], new[0]) and np.allclose(old[1], new[1])


# --------------------------------------------------------------------- into the field


def test_the_starting_field_survives_the_round_trip(engine):
    field = engine.field
    ratings = start_ratings(field)
    teams = [field.constructors[c] for c in field.team_of]
    quali, _ = ratings.pace(field.drivers, teams)
    race, _ = ratings.pace(field.drivers, teams, race=True)
    assert np.allclose(quali - quali.min(), field.quali_pace - field.quali_pace.min())
    scaled = race / ratings.params.race_scale
    assert np.allclose(scaled - scaled.min(), field.race_pace - field.race_pace.min())


def test_no_results_changes_nothing(engine):
    empty = season(engine.field, engine.field.quali_pace, engine.field.race_pace, [1], np.random.default_rng(0))[:0]
    assert learn(engine.field, empty, NO_STOPS) is engine.field


def test_certainty_grows_with_rounds(engine, rng):
    field = engine.field.replace(pace_sd=np.full(22, 0.8))
    table = season(field, field.quali_pace, field.race_pace, range(1, 9), rng)
    sd = [learn(field, table[table["round"] <= n], NO_STOPS).pace_sd.mean() for n in (1, 3, 8)]
    assert sd[0] > sd[1] > sd[2] > 0


def test_missing_rounds_only_add_uncertainty(engine, rng):
    field = engine.field
    table = season(field, field.quali_pace, field.race_pace, [1, 2], rng)
    late = table.assign(round=table["round"].replace({2: 6}))
    a, b = rate(field, table), rate(field, late)
    assert np.trace(b.cov) > np.trace(a.cov)


# ------------------------------------------------------------------------ reliability


def test_retirements_move_towards_the_evidence(engine, rng):
    field = engine.field
    table = season(field, field.quali_pace, field.race_pace, range(1, 11), rng)
    team = field.constructors[0]
    table.loc[(table["team"] == team) & (table["round"] <= 5), "finish"] = np.nan
    out = update_retirements(field, table)
    assert field.mech_dnf[0] < out.mech_dnf[0] < 0.5
    assert (out.mech_dnf[1:] < field.mech_dnf[1:]).all()  # ten clean races each
    pair = field.team_of == 0
    ratio = out.driver_dnf[pair] / field.driver_dnf[pair]
    assert np.allclose(ratio, out.mech_dnf[0] / field.mech_dnf[0])


def test_a_car_that_never_started_is_not_a_retirement(engine, rng):
    field = engine.field
    table = season(field, field.quali_pace, field.race_pace, [1], rng)
    row = table["driver_id"] == field.drivers[0]
    table.loc[row, "finish"] = np.nan
    assert (update_retirements(field, table.assign(started=~row)).mech_dnf <= field.mech_dnf).all()


def test_pit_crews(engine, rng):
    field = engine.field
    team, times = field.constructors[1], np.r_[rng.normal(2.1, 0.05, 40), [4.5, 5.0, 40.0]]
    stops = pd.DataFrame({"round": 1, "team": team, "driver_id": "X", "stop_s": times})
    out = update_stops(field, stops)
    assert 2.1 < out.pit_median[1] < field.pit_median[1]
    assert 0 < out.pit_slow[1] < 0.2
    assert out.pit_median[0] == field.pit_median[0]
    assert update_stops(field, stops[:0]) is field
