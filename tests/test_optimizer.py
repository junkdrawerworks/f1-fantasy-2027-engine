"""The transfer model: the budget cap, hits, carry-over and chips.

Most of the assurance comes from ``test_matches_brute_force``: on small pools every possible
sequence of teams and chips is enumerated with plain Python and the two answers must agree.
"""

import itertools
from dataclasses import replace

import numpy as np
import pytest

from engine.rules import Rules
from engine.transfers import (
    AUTOPILOT,
    FINAL_FIX,
    LIMITLESS,
    NO_NEGATIVE,
    TRIPLE,
    WILDCARD,
    hits,
    net_transfers,
    next_free_transfers,
)
from optimizer.horizon import HorizonProblem, solve_horizon
from optimizer.milp import Infeasible
from optimizer.recommend import recommend, sampled_points
from optimizer.season import ChipSchedule, assign_chips, budget_value

SMALL = Rules(n_drivers=2, n_constructors=1)
DRIVERS, TEAMS = ("a", "b", "c", "d", "e"), ("X", "Y", "Z")


def small(rng, weeks=2, **kw):
    """A random problem small enough to enumerate: 30 possible teams a week."""
    price = np.r_[rng.uniform(5, 25, 5), rng.uniform(8, 30, 3)].round(1)
    path = np.vstack([price, price + rng.choice([-0.6, -0.2, 0.2, 0.6], (weeks, 8)).cumsum(0)]).round(1)
    xp = rng.normal(15, 14, (weeks, 8))
    lineup = kw.pop("lineup", ("a", "b", "X"))
    defaults = dict(
        rules=SMALL,
        assets=DRIVERS + TEAMS,
        n_drivers_pool=5,
        rounds=tuple(range(5, 5 + weeks)),
        xp=xp,
        xp_no_negative=xp + rng.uniform(0, 6, xp.shape),
        price=path,
        lineup=lineup,
        bank=float(rng.uniform(0, 12).__round__(1)),
        free_transfers=int(rng.integers(1, 4)),
        budget_value=float(rng.uniform(0, 3)),
    )
    return HorizonProblem(**{**defaults, **kw})


ALL_TEAMS = [(*pair, team) for pair in itertools.combinations(DRIVERS, 2) for team in TEAMS]


def week_score(p, t, team, chip):
    """Best points a team can score in a week: the 2x (and 3x) go to its best drivers."""
    at = {a: i for i, a in enumerate(p.assets)}
    table = (p.xp_no_negative if chip == NO_NEGATIVE else p.xp)[t]
    points = [table[at[a]] for a in team]
    one, two = sorted(points[: p.rules.n_drivers], reverse=True)[:2]
    if chip == TRIPLE:
        return sum(points) + max(2 * one + two, one + 2 * two)
    return sum(points) + one


def brute_force(p, chips=()):
    at = {a: i for i, a in enumerate(p.assets)}
    n_weeks = len(p.rounds)
    limitless = [max(week_score(p, t, team, None) for team in ALL_TEAMS) for t in range(n_weeks)]
    cost = {(t, team): sum(p.price[t][at[a]] for a in team) for t in range(n_weeks + 1) for team in ALL_TEAMS}
    start_worth = p.bank + sum(p.price[0][at[a]] for a in p.lineup)

    def go(t, held, bank, free, left):
        if t == n_weeks:
            w = p.discount ** (n_weeks - 1)
            carried = free - p.rules.free_transfers
            return w * (p.carry_value * carried + p.budget_value * (bank + cost[t, held] - start_worth))
        best = -np.inf
        for chip in (None, *left):
            rest = tuple(c for c in left if c != chip)
            first = p.first_race and t == 0
            if first and chip in (WILDCARD, LIMITLESS):
                continue
            for team in [held] if chip == LIMITLESS else ALL_TEAMS:
                cash = bank + (cost[t, held] if held else 0) - cost[t, team]
                if cash < -1e-9:
                    continue
                n = net_transfers(held, team)
                score = limitless[t] if chip == LIMITLESS else week_score(p, t, team, chip)
                score -= p.rules.transfer_penalty * hits(n, free, chip, first_race=first)
                after = next_free_transfers(p.rules, n, free, chip, first_race=first)
                best = max(best, p.discount**t * score + go(t + 1, team, cash, after, rest))
        return best

    return go(0, p.lineup, p.bank, p.free_transfers, tuple(chips))


@pytest.mark.parametrize("seed", range(12))
def test_matches_brute_force(seed):
    p = small(np.random.default_rng(seed), weeks=3)
    assert solve_horizon(p, gap=1e-9).objective == pytest.approx(brute_force(p), abs=1e-4)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("chips", [(WILDCARD, TRIPLE), (LIMITLESS, NO_NEGATIVE), (WILDCARD, LIMITLESS)])
def test_matches_brute_force_with_chips(seed, chips):
    p = small(np.random.default_rng(100 + seed))
    p = replace(p, chip_weeks=dict.fromkeys(chips, (0, 1)))
    assert solve_horizon(p, gap=1e-9).objective == pytest.approx(brute_force(p, chips), abs=1e-4)


@pytest.mark.parametrize("seed", range(4))
def test_matches_brute_force_before_the_first_race(seed):
    p = small(np.random.default_rng(200 + seed), lineup=(), bank=50.0, free_transfers=0, first_race=True)
    p = replace(p, chip_weeks={WILDCARD: (0, 1)})
    assert solve_horizon(p, gap=1e-9).objective == pytest.approx(brute_force(p, (WILDCARD,)), abs=1e-4)


# --------------------------------------------------------------------- budget cap


@pytest.mark.parametrize("seed", range(10))
def test_never_over_budget_and_books_balance(seed):
    p = small(np.random.default_rng(300 + seed), weeks=4)
    at = {a: i for i, a in enumerate(p.assets)}
    held, bank = p.lineup, p.bank
    for t, week in enumerate(solve_horizon(p).weeks):
        bank += sum(p.price[t][at[a]] for a in week.sells) - sum(p.price[t][at[a]] for a in week.buys)
        assert bank >= -1e-6
        assert week.bank == pytest.approx(bank, abs=2e-3)
        assert set(week.lineup) == set(held) - set(week.sells) | set(week.buys)
        held = week.lineup


def test_exact_fit_survives_the_simulated_price_table(outlook, dataset):
    now = dataset.prices_for(4)
    assert outlook.price[0].tolist() == [now[a] for a in outlook.assets]


def test_can_spend_the_last_tenth_but_not_one_more():
    xp = np.array([[10, 10, 50, 0, 0, 10, 0, 0.0]])
    price = np.repeat([[10, 10, 13.2, 30, 30, 20, 30, 30.0]], 2, axis=0)
    p = HorizonProblem(SMALL, DRIVERS + TEAMS, 5, (1,), xp, xp, price, ("a", "b", "X"), 3.2, 2)
    exact = solve_horizon(p)
    assert exact.weeks[0].buys == ("c",) and exact.weeks[0].bank == 0
    assert solve_horizon(replace(p, bank=3.1)).weeks[0].buys == ()


def test_first_team_respects_the_cost_cap(outlook):
    p = outlook.problem(0, 1, lineup=(), bank=100.0, free_transfers=0, first_race=True)
    week = solve_horizon(p).weeks[0]
    assert week.team_value <= 100 and week.bank == pytest.approx(100 - week.team_value, abs=2e-3)
    assert week.hits == 0 and len(week.buys) == 7


def test_limitless_ignores_the_cap_and_hands_the_team_back(outlook, demo_team):
    p = outlook.problem(0, 2, lineup=demo_team.lineup, bank=demo_team.bank, free_transfers=3, chip_fixed={LIMITLESS: 0})
    now, after = solve_horizon(p).weeks
    cost = sum(outlook.price[0, outlook.indices(now.scoring_lineup)])
    assert cost > 104 and set(now.lineup) == set(demo_team.lineup)
    assert now.hits == 0 and now.bank == pytest.approx(demo_team.bank)
    assert after.free_transfers == 2  # nothing carries over


def test_over_budget_start_is_rejected(rng):
    with pytest.raises(ValueError, match="negative"):
        solve_horizon(small(rng, bank=-0.5))


def test_wrong_team_shape_is_rejected(rng):
    with pytest.raises(ValueError, match="2 drivers and 1 constructors"):
        solve_horizon(small(rng, lineup=("a", "b", "c")))


def test_impossible_locks_raise(rng):
    with pytest.raises(Infeasible):
        solve_horizon(small(rng, locked=("a", "b", "c")))


def test_locks_and_bans(rng):
    week = solve_horizon(small(rng, bank=60.0, free_transfers=3, locked=("e",), banned=("a", "X"))).weeks[0]
    assert "e" in week.lineup and not {"a", "X"} & set(week.lineup)


# -------------------------------------------------------- hits, carry-over, composition


def one_week(xp, **kw):
    """Six drivers' worth of choice at one price, so only points and hits matter."""
    xp = np.array([xp], float)
    base = dict(lineup=("a", "b", "X"), bank=0.0, free_transfers=2, carry_value=0.0)
    return HorizonProblem(SMALL, DRIVERS + TEAMS, 5, (1,), xp, xp, np.full((2, 8), 10.0), **{**base, **kw})


@pytest.mark.parametrize("gain, moves", [(9.9, 1), (10.1, 2)])
def test_a_hit_is_taken_only_when_it_gains_more_than_ten(gain, moves):
    # One free transfer. b -> c gains 30 for free; X -> Y gains ``gain`` but costs a hit.
    p = one_week([50, 0, 30, 0, 0, 0, gain, 0], free_transfers=1)
    week = solve_horizon(p, gap=1e-9).weeks[0]
    assert len(week.buys) == moves and week.hits == moves - 1


def test_waits_a_week_rather_than_pay_a_hit():
    # The second upgrade is worth 6 a week: not a hit, but it is made free in week two.
    xp = np.array([[50, 0, 30, 0, 0, 0, 6, 0]] * 2, float)
    p = HorizonProblem(SMALL, DRIVERS + TEAMS, 5, (1, 2), xp, xp, np.full((3, 8), 10.0), ("a", "b", "X"), 0.0, 1)
    first, second = solve_horizon(p, gap=1e-9).weeks
    assert (first.buys, first.hits, second.buys, second.hits) == (("c",), 0, ("Y",), 0)


def test_saves_a_transfer_for_a_bigger_week():
    # Nothing to do now, three moves wanted next week: hold, carry one, pay nothing.
    xp = np.array([[20, 20, 0, 0, 0, 20, 0, 0], [0, 0, 40, 40, 0, 0, 40, 0]], float)
    p = HorizonProblem(SMALL, DRIVERS + TEAMS, 5, (1, 2), xp, xp, np.full((3, 8), 10.0), ("a", "b", "X"), 0.0, 2)
    first, second = solve_horizon(p, gap=1e-9).weeks
    assert first.buys == () and second.free_transfers == 3 and len(second.buys) == 3 and second.hits == 0


def test_forced_transfer_count(rng):
    p = small(rng, bank=60.0)
    for k in range(4):
        assert len(solve_horizon(replace(p, transfers_now=k)).weeks[0].buys) == k


def test_wildcard_allows_a_full_rebuild_without_hits():
    p = one_week([0, 0, 30, 30, 0, 0, 30, 0], free_transfers=0, chip_fixed={WILDCARD: 0})
    week = solve_horizon(p).weeks[0]
    assert len(week.buys) == 3 and week.hits == 0


def test_buys_ahead_of_a_price_rise_when_budget_matters():
    # c scores no more than the team does, but is about to gain $0.6M. One free transfer: using
    # it gives up the carried one, which is worth a point.
    xp, price = np.zeros((1, 8)), np.full((2, 8), 10.0)
    price[1, 2] = 10.6
    p = HorizonProblem(SMALL, DRIVERS + TEAMS, 5, (1,), xp, xp, price, ("a", "b", "X"), 0.0, 1)
    assert solve_horizon(replace(p, budget_value=2.0)).weeks[0].buys == ("c",)  # 1.2 points
    assert solve_horizon(replace(p, budget_value=1.0)).weeks[0].buys == ()  # 0.6 points


def test_every_team_is_five_drivers_and_two_constructors(outlook, demo_team):
    plan = solve_horizon(
        outlook.problem(0, 3, lineup=demo_team.lineup, bank=demo_team.bank, free_transfers=2), gap=1e-3
    )
    drivers = set(outlook.assets[: outlook.n_drivers])
    for week in plan.weeks:
        assert len(set(week.lineup)) == 7 and len(drivers & set(week.lineup)) == 5


# ------------------------------------------------------------------- boost and chips


def test_boost_goes_to_the_best_driver_never_a_constructor():
    week = solve_horizon(one_week([20, 30, 0, 0, 0, 90, 0, 0])).weeks[0]
    assert week.boost == "b" and week.expected_points == pytest.approx(20 + 30 + 90 + 30)


def test_triple_goes_to_the_best_driver_and_double_to_the_next():
    week = solve_horizon(one_week([20, 30, 0, 0, 0, 90, 0, 0], chip_fixed={TRIPLE: 0})).weeks[0]
    assert (week.triple, week.boost) == ("b", "a")
    assert week.expected_points == pytest.approx(140 + 20 + 60)


def test_first_race_locks_wildcard_and_limitless():
    p = one_week([1, 1, 30, 30, 30, 1, 30, 30], first_race=True, chip_weeks={WILDCARD: (0,), LIMITLESS: (0,)})
    assert solve_horizon(p).weeks[0].chip is None


def test_chip_is_kept_when_later_is_worth_more():
    p = one_week([20, 30, 0, 0, 0, 0, 0, 0], chip_weeks={TRIPLE: (0,)})
    assert solve_horizon(p).weeks[0].chip == TRIPLE
    assert solve_horizon(replace(p, chip_reserve={TRIPLE: 90.0})).weeks[0].chip is None


def test_assignment_uses_each_chip_once_and_one_chip_a_round():
    gain = {
        TRIPLE: np.array([10.0, 50.0, 20.0]),
        WILDCARD: np.array([np.nan, 45.0, 30.0]),
        AUTOPILOT: np.array([5.0, 6.0, 7.0]),
    }
    assert assign_chips(gain) == {TRIPLE: 1, WILDCARD: 2, AUTOPILOT: 0}


def test_a_chip_that_only_hurts_is_not_scheduled():
    assert assign_chips({WILDCARD: np.array([-1.0, -5.0])}) == {}
    assert assign_chips({}) == {}


def test_assignment_matches_brute_force(rng):
    for _ in range(10):
        table = rng.uniform(0, 50, (3, 5))
        got = assign_chips(dict(zip("xyz", table, strict=True)))
        best = max(sum(table[i, t] for i, t in enumerate(ts)) for ts in itertools.permutations(range(5), 3))
        assert sum(table["xyz".index(c), t] for c, t in got.items()) == pytest.approx(best)


# -------------------------------------------------------------------- recommendation


@pytest.fixture(scope="module")
def rec(outlook, demo_team):
    return recommend(
        outlook,
        lineup=demo_team.lineup,
        bank=demo_team.bank,
        free_transfers=2,
        horizon=2,
        max_transfers=4,
        rounds_left=21,
        chips_available=(WILDCARD, LIMITLESS, TRIPLE, NO_NEGATIVE, AUTOPILOT, FINAL_FIX),
    )


def test_one_plan_for_each_transfer_count_ranked_by_value(rec):
    assert sorted(p.n_transfers for p in rec.plans) == [0, 1, 2, 3, 4]
    assert [p.value for p in rec.plans] == pytest.approx(sorted((p.value for p in rec.plans), reverse=True), abs=0.01)


def test_hit_cost_follows_the_transfer_count(rec):
    assert {p.n_transfers: p.hit_cost for p in rec.plans} == {0: 0, 1: 0, 2: 0, 3: 10, 4: 20}


def test_deltas_are_against_holding(rec):
    hold = next(p for p in rec.plans if p.n_transfers == 0)
    assert hold.delta_xp_now == hold.delta_xp_horizon == hold.delta_value == hold.delta_budget == 0
    for p in rec.plans:
        assert p.delta_xp_now == pytest.approx(p.xp_now - p.hit_cost - hold.xp_now)


def test_simulated_points_average_to_the_plan(rec, outlook):
    for p in rec.plans:
        assert sampled_points(outlook, p.plan).mean(1).sum() == pytest.approx(p.xp_horizon, abs=0.01)


def test_hit_verdict_adds_up(rec, outlook):
    v = rec.hit
    assert v.best_free.hit_cost == 0 and v.best_hit.hit_cost == v.cost > 0
    assert v.net_value == pytest.approx(v.best_hit.value - v.best_free.value)
    assert v.justified == (v.net_value > 1e-3 * abs(v.best_free.value))
    assert 0 <= v.p_pays_off <= 1
    assert v.text.startswith("Take" if v.justified else "Do not take")


def test_no_hit_is_recommended_when_no_upgrade_is_worth_one(outlook, demo_team):
    flat = replace_outlook(outlook, xp=np.full_like(outlook.xp, 10.0))
    rec = recommend(flat, lineup=demo_team.lineup, bank=demo_team.bank, free_transfers=2, horizon=2, price_weight=0)
    assert rec.best.n_transfers == 0 and not rec.hit.justified


def replace_outlook(outlook, **kw):
    copy = type(outlook)(
        outlook.rules, outlook.weekends, outlook.price, outlook.price_rise_prob, outlook.xp, outlook.xp_no_negative
    )
    for key, value in kw.items():
        setattr(copy, key, value)
    return copy


def test_every_chip_is_offered_and_none_hurts(rec):
    by_chip = {c.chip: c for c in rec.chips}
    assert len(by_chip) == 6
    slack = 0.5  # solver tolerance
    assert all(c.gain_now > -slack for c in rec.chips)
    assert all(c.plan.weeks[0].chip == c.chip for c in rec.chips)
    assert by_chip[LIMITLESS].gain_now > by_chip[WILDCARD].gain_now - slack


def test_chip_gain_is_against_never_playing_it_even_if_planned_for_next_week(rec, outlook, demo_team):
    """A chip the season plan has next week is worth its full gain now, not now minus then."""
    blank = np.zeros(len(outlook.rounds))
    plan = ChipSchedule(outlook.rounds, {TRIPLE: blank, NO_NEGATIVE: blank}, {TRIPLE: 5, NO_NEGATIVE: 4}, None, None)
    again = recommend(
        outlook, lineup=demo_team.lineup, bank=demo_team.bank, free_transfers=2, horizon=2, max_transfers=2,
        rounds_left=21, chips_available=(TRIPLE, NO_NEGATIVE), schedule=plan,
    )  # fmt: skip
    got, alone = ({c.chip: c for c in r.chips} for r in (again, rec))
    assert got[TRIPLE].gain_now == pytest.approx(alone[TRIPLE].gain_now, abs=1.0)
    assert got[NO_NEGATIVE].play_now and not got[TRIPLE].play_now


def test_first_race_offers_a_whole_new_team(outlook):
    rec = recommend(
        outlook, lineup=(), bank=100.0, free_transfers=0, first_race=True, horizon=2, chips_available=(WILDCARD, TRIPLE)
    )
    assert rec.best.label == "New team" and rec.best.hit_cost == 0 and rec.hit is None
    assert [c.chip for c in rec.chips] == [TRIPLE]


def test_first_race_changes_are_unlimited(outlook, demo_team):
    rec = recommend(outlook, lineup=demo_team.lineup, bank=demo_team.bank, free_transfers=0, first_race=True, horizon=1)
    assert len(rec.plans) <= 2 and all(p.hit_cost == 0 for p in rec.plans)


def test_budget_is_worth_something_but_nothing_after_the_last_race(outlook):
    assert budget_value(outlook, budget=100, rounds_left=0) == 0
    assert 0 < budget_value(outlook, budget=100, rounds_left=1) < 10


def test_season_plan(engine, demo_team, settings):
    """The last four rounds: every chip has a round of its own at most, and the total adds up."""
    team = replace(demo_team, round=21)
    late = engine.outlook(21, engine.simulate(21, settings=settings), settings)
    plan = engine.chip_schedule(late, team, window=2)
    assert plan.rounds == (21, 22, 23, 24)
    assert len(set(plan.assignment.values())) == len(plan.assignment) == 4  # six chips, four rounds
    assert {w.round: w.chip for w in plan.with_chips.weeks} == {r: c for c, r in plan.assignment.items()}
    assert plan.total_gain > 0
    team = replace(team, chips_used=dict.fromkeys((WILDCARD, LIMITLESS, TRIPLE, NO_NEGATIVE), 1))
    assert set(engine.chip_schedule(late, team, window=2).gain) == {AUTOPILOT, FINAL_FIX}
