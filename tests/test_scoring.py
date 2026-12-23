"""Every line of the F1 Fantasy scoring rules, including the ones that only matter once a year."""

import numpy as np
import pytest

from engine.rules import Rules
from engine.scoring import (
    score_constructors,
    score_pit_stops,
    score_progression,
    score_qualifying,
    score_race,
    score_team,
    total,
    total_no_negative,
)

R = Rules()


def quali(position, **kw):
    return float(total(score_qualifying(R, [position], **{k: [v] for k, v in kw.items()}))[0])


def race(grid, finish, *, classified=True, sprint=False, overtakes=0, **flags):
    cats = score_race(
        R, [grid], [finish], [classified], [overtakes], sprint=sprint, **{k: [v] for k, v in flags.items()}
    )
    return float(total(cats)[0])


# ------------------------------------------------------------------------ qualifying


@pytest.mark.parametrize("position", range(1, 23))
def test_qualifying_position_points(position):
    assert quali(position) == max(0, 11 - position)


def test_no_time_in_q1_costs_five():
    assert quali(22, no_time=True) == -5


def test_qualifying_dsq_loses_the_position_points_as_well():
    assert quali(1, dsq=True) == -5


def test_no_time_and_dsq_is_not_charged_twice():
    assert quali(22, no_time=True, dsq=True) == -5


@pytest.mark.parametrize(
    "q2, q3, expected",
    [
        ([0, 0], [0, 0], -1),
        ([1, 0], [0, 0], 1),
        ([1, 1], [0, 0], 3),
        ([1, 0], [1, 0], 5),
        ([1, 1], [1, 0], 5),  # tiers do not stack
        ([1, 1], [1, 1], 10),
    ],
)
def test_constructor_progression_bonus(q2, q3, expected):
    assert score_progression(R, q2, q3) == expected


def test_constructor_qualifying_adds_both_drivers_and_the_bonus():
    cats = score_qualifying(R, np.array([1, 4]))
    con = score_constructors(R, cats, np.array([[0, 1]]), reached_q2=[1, 1], reached_q3=[1, 1])
    assert total(con)[0] == 10 + 7 + 10


def test_constructor_takes_an_extra_five_for_a_qualifying_dsq():
    # Red Bull, Miami 2026: P2 and a disqualification. Bonus 5 for one car in Q3, then -5 extra.
    cats = score_qualifying(R, np.array([2, 22]), dsq=[False, True])
    con = score_constructors(R, cats, np.array([[0, 1]]), reached_q2=[1, 0], reached_q3=[1, 0], quali_dsq=[False, True])
    assert total(con)[0] == 9 - 5 + 5 - 5


# ------------------------------------------------------------------------------ race


@pytest.mark.parametrize(
    "finish, points", list(zip(range(1, 23), [25, 18, 15, 12, 10, 8, 6, 4, 2, 1] + [0] * 12, strict=True))
)
def test_race_result_points(finish, points):
    assert race(finish, finish) == points


def test_positions_gained_pay_one_each():
    assert race(15, 11) == 4


def test_positions_lost_cost_one_each_without_a_cap_in_the_race():
    assert race(1, 22) == -21


def test_positions_are_measured_from_the_grid_not_from_qualifying():
    # Pole in qualifying, a 10-place penalty, finishes 5th: +6 places, not -4.
    grid_after_penalty, finish = 11, 5
    assert quali(1) + race(grid_after_penalty, finish) == 10 + 10 + 6


def test_pit_lane_starter_gains_from_the_back():
    assert race(22, 10) == 1 + 12


def test_overtakes_pay_one_each_on_top_of_positions():
    assert race(10, 8, overtakes=7) == 4 + 2 + 7


def test_fastest_lap_is_ten_even_outside_the_points():
    assert race(15, 15, fastest_lap=True) == 10


def test_driver_of_the_day_is_ten():
    assert race(3, 3, dotd=True) == 15 + 10


def test_dnf_is_minus_twenty_and_nothing_for_positions():
    assert race(1, 22, classified=False) == -20
    assert race(22, 15, classified=False) == -20


def test_dnf_keeps_overtakes_and_fastest_lap():
    assert race(10, 20, classified=False, overtakes=6) == -14
    assert race(10, 20, classified=False, overtakes=6, fastest_lap=True) == -4


def test_dsq_loses_everything_scored_in_the_session():
    assert race(5, 1, dsq=True, overtakes=9, fastest_lap=True, dotd=True) == -20


def test_absent_driver_collects_every_not_classified_penalty():
    # Qualifying -5, Sprint -10, race -20.
    points = quali(22, no_time=True) + race(22, 22, classified=False, sprint=True) + race(22, 22, classified=False)
    assert points == -35


# ---------------------------------------------------------------------------- sprint


@pytest.mark.parametrize("finish, points", list(zip(range(1, 11), [8, 7, 6, 5, 4, 3, 2, 1, 0, 0], strict=True)))
def test_sprint_result_points(finish, points):
    assert race(finish, finish, sprint=True) == points


def test_sprint_fastest_lap_is_five():
    assert race(12, 12, sprint=True, fastest_lap=True) == 5


def test_sprint_positions_lost_are_capped_at_ten():
    assert race(1, 22, sprint=True) == -10
    assert race(1, 11, sprint=True) == -10
    assert race(1, 10, sprint=True) == -9


def test_sprint_positions_gained_are_not_capped():
    assert race(22, 9, sprint=True) == 13


def test_sprint_dnf_is_minus_ten():
    assert race(4, 20, classified=False, sprint=True, overtakes=2) == -8


def test_there_is_no_driver_of_the_day_in_a_sprint():
    cats = score_race(R, [1], [1], [True], sprint=True, dotd=[True])
    assert "r_dotd" not in cats and total(cats)[0] == 8


def test_sprint_dsq_costs_the_constructor_an_extra_ten():
    # Checked against the official score for Audi, Miami Sprint 2026.
    cats = score_race(R, [9, 12], [9, 12], [False, True], dsq=[True, False], sprint=True)
    con = score_constructors(R, cats, np.array([[0, 1]]), sprint_dsq=[True, False])
    assert total(con)[0] == -20  # -10 driver, -10 extra


# ---------------------------------------------------------------- constructor in the race


def test_constructor_adds_both_drivers_except_driver_of_the_day():
    cats = score_race(R, [1, 4], [1, 2], [True, True], [0, 3], [False, True], [True, False])
    con = score_constructors(R, cats, np.array([[0, 1]]))
    assert total(cats).tolist() == [35, 18 + 2 + 3 + 10]
    assert total(con)[0] == 25 + 18 + 2 + 3 + 10


def test_constructor_race_dsq_contributes_minus_thirty():
    cats = score_race(R, [1, 2], [1, 2], [True, True], dsq=[True, False])
    con = score_constructors(R, cats, np.array([[0, 1]]), race_dsq=[True, False])
    assert total(con)[0] == -30 + 18


# ------------------------------------------------------------------------- pit stops


@pytest.mark.parametrize(
    "seconds, points",
    [
        (1.85, 20), (1.99, 20), (2.00, 10), (2.19, 10), (2.20, 5), (2.49, 5),
        (2.50, 2), (2.99, 2), (3.00, 0), (3.01, 0), (45.0, 0),
    ],
)  # fmt: skip
def test_pit_stop_tiers(seconds, points):
    # A quicker rival takes the fastest-stop bonus, so only the tier is left.
    assert total(score_pit_stops(R, [seconds, 1.81]))[0] == points


def test_pit_times_are_judged_to_the_hundredth():
    assert score_pit_stops(R, [2.196, 1.9])["p_tier"][0] == 5  # published as 2.20
    assert score_pit_stops(R, [2.194, 1.9])["p_tier"][0] == 10  # published as 2.19


def test_fastest_stop_bonus():
    assert total(score_pit_stops(R, [2.30, 2.60, 3.40])).tolist() == [5 + 5, 2, 0]


def test_fastest_stop_bonus_is_paid_even_if_it_was_slow():
    assert total(score_pit_stops(R, [3.40, 4.00])).tolist() == [5, 0]


def test_world_record_bonus_needs_a_new_record():
    assert total(score_pit_stops(R, [1.79, 2.6])).tolist() == [20 + 5 + 15, 2]
    assert total(score_pit_stops(R, [1.80, 2.6])).tolist() == [20 + 5, 2]  # equalled, not beaten


def test_a_team_that_never_stopped_scores_no_pit_points():
    assert total(score_pit_stops(R, [np.nan, 2.6])).tolist() == [0, 2 + 5]
    assert total(score_pit_stops(R, [np.nan, np.nan])).tolist() == [0, 0]


# ----------------------------------------------------------------------- no negative


def test_no_negative_floors_each_category_not_the_total():
    # Verstappen, China 2026: 16 overtakes, then a DNF. -4 normally, +16 with the chip.
    cats = score_race(R, [5], [20], [False], [16])
    assert total(cats)[0] == -4 and total_no_negative(cats)[0] == 16


def test_no_negative_combines_a_constructors_drivers_before_the_floor():
    # Mercedes, Miami Sprint 2026: Antonelli lost four places, Russell gained two. The team's
    # category is -2, so the chip gives back 2, not 4.
    cats = score_race(R, [1, 6], [5, 4], [True, True], sprint=True)
    con = score_constructors(R, cats, np.array([[0, 1]]))
    assert total_no_negative(con)[0] - total(con)[0] == 2
    assert (total_no_negative(cats) - total(cats)).tolist() == [4, 0]


def test_no_negative_covers_the_q1_team_penalty():
    cats = score_qualifying(R, np.array([18, 20]))
    con = score_constructors(R, cats, np.array([[0, 1]]), reached_q2=[0, 0], reached_q3=[0, 0])
    assert total(con)[0] == -1 and total_no_negative(con)[0] == 0


# ------------------------------------------------------------------------------ team

POINTS = {"A": 30, "B": 20, "C": 10, "D": -8, "E": 4, "X": 60, "Y": 25}
BASE = sum(POINTS.values())


def test_boost_doubles_one_driver():
    assert score_team(R, POINTS, POINTS, boost="A") == BASE + 30


def test_boost_doubles_a_negative_score_too():
    assert score_team(R, POINTS, POINTS, boost="D") == BASE - 8


def test_triple_boost_is_on_top_of_the_normal_boost():
    assert score_team(R, POINTS, POINTS, boost="B", triple="A") == BASE + 20 + 60


def test_triple_and_double_cannot_share_a_driver():
    with pytest.raises(ValueError, match="different drivers"):
        score_team(R, POINTS, POINTS, boost="A", triple="A")


def test_each_hit_costs_ten():
    assert score_team(R, POINTS, POINTS, boost="A", hits=3) == BASE + 30 - 30


def test_late_team_creation_costs_ten():
    assert score_team(R, POINTS, POINTS, boost="A", late_creation=True) == BASE + 20


def test_boost_must_be_in_the_team():
    with pytest.raises(ValueError, match="not in the team"):
        score_team(R, POINTS, ["A", "B"], boost="C")


def test_vectorised_scoring_matches_one_race_at_a_time():
    rng = np.random.default_rng(1)
    grid = np.array([rng.permutation(22) + 1 for _ in range(50)])
    finish = np.array([rng.permutation(22) + 1 for _ in range(50)])
    ok, passes = rng.random((50, 22)) > 0.2, rng.integers(0, 12, (50, 22))
    together = total(score_race(R, grid, finish, ok, passes))
    for i in range(50):
        assert (total(score_race(R, grid[i], finish[i], ok[i], passes[i])) == together[i]).all()
