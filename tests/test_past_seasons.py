"""Seasons with invented prices: the right points, prices that only look back, and no leaks."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from backtest import seasons
from backtest.past_seasons import DRIVER_LADDER, TEAM_LADDER, opening_prices, price_season, rules_for, score_round
from backtest.replay import _fewest_swaps, replay
from backtest.seasons import Run, advice, interval, lead_by_round, report, rounds_to_check, scramble
from data.history import History
from engine.pipeline import Settings
from engine.rules import Rules
from modeling.ratings import RatingParams
from optimizer.milp import Infeasible

NAMES = {"MER": "Mercedes", "FER": "Ferrari", "MCL": "McLaren", "RBR": "Red Bull Racing", "VRB": "AlphaTauri",
         "ALP": "Alpine", "AUD": "Alfa Romeo", "HAA": "Haas F1 Team", "WIL": "Williams", "AMR": "Aston Martin"}  # fmt: skip
TEAMS = list(NAMES)
CARS = [f"{t[:2]}{i}" for t in TEAMS for i in (1, 2)]  # quickest first
SEAT = {c: TEAMS[i // 2] for i, c in enumerate(CARS)}


class FakeApi:
    """Everyone qualifies and finishes in order, unless told otherwise."""

    def __init__(self, quali=CARS, race=CARS, *, out=(), dns=(), passes=None, quickest="ME1", seat=SEAT):
        self.order, self.out, self.dns = {1: list(quali), 2: list(race)}, set(out), set(dns)
        self.passes, self.quickest, self.seat = passes or {}, quickest, seat

    def drivers(self, key):
        ids = self.order[key]
        return pd.DataFrame({"driver_id": ids, "team": [NAMES[self.seat[d]] for d in ids]})

    def results(self, key):
        ids = self.order[key]
        gone = [key == 2 and d in self.out | self.dns for d in ids]
        place = [np.nan if g else i + 1.0 for i, g in enumerate(gone)]
        return pd.DataFrame(
            {"driver_id": ids, "position": place, "dns": [key == 2 and d in self.dns for d in ids], "dsq": False}
        )

    def starting_grid(self, key):
        return pd.DataFrame({"driver_id": self.order[1], "position": range(1, len(self.order[1]) + 1)})

    def overtakes(self, key):
        return pd.Series(self.passes, dtype=float)

    def laps(self, key):
        ids = self.order[2]
        return pd.DataFrame({"driver_id": ids, "lap_time_s": [80.0 if d == self.quickest else 81.0 for d in ids]})


RACE = {"round": 1, "keys": {"Qualifying": 1, "Race": 2}}


def scored(api, regulars=None):
    return score_round(api, RACE, rules_for(20), regulars or {}).set_index("asset_id")


def test_points_follow_the_rulebook():
    swap = ["ME2", "ME1", *CARS[2:]]
    t = scored(FakeApi(race=swap, out=["AM2"], passes={"ME2": 5}, quickest="ME2"))
    assert t.points["ME2"] == 9 + 25 + 1 + round(5 * 0.42) + 10  # P2 on the grid, won, fastest lap
    assert t.points["ME1"] == 10 + 18 - 1
    assert t.points["AM2"] == -20 and t.points_no_negative["AM2"] == 0
    assert t.race_points["ME1"] == 17
    # Both drivers, plus 10 for two cars in Q3. No pit stops: nobody recorded them.
    assert t.points["MER"] == t.points["ME1"] + t.points["ME2"] + 10
    assert t.points["ALP"] == t.points["AL1"] + t.points["AL2"] + 3  # P11 and P12 of 20: both in Q2
    assert t.points["AUD"] == t.points["AU1"] + t.points["AU2"] + 3
    assert t.points["WIL"] == t.points["WI1"] + t.points["WI2"] - 1


def test_a_car_that_stays_in_the_garage_is_still_on_sale():
    api = FakeApi(quali=[c for c in CARS if c != "WI2"], race=[c for c in CARS if c != "WI2"])
    t = scored(api, {"WIL": ["WI1", "WI2", "OLD"]})
    assert (t.team == "WIL").sum() == 3 and t.points["WI2"] == 0


def test_withdrawing_after_qualifying_counts_as_not_classified():
    t = scored(FakeApi(dns=["FE1"]))
    assert t.points["FE1"] == 8 - 20


def test_opening_prices_use_last_season_and_the_ladder():
    last = pd.DataFrame(
        [dict(round=r, driver_id=c, team=SEAT[c], finish=i + 1.0) for r in range(20) for i, c in enumerate(CARS)]
    )
    entry = pd.Series(SEAT)
    price = opening_prices(last, entry)
    assert price["ME1"] == max(DRIVER_LADDER) and price["AM2"] == min(DRIVER_LADDER)
    assert price["MER"] == max(TEAM_LADDER) and price["AMR"] == min(TEAM_LADDER)
    # A newcomer is priced by the car: ahead of a slow car's regulars, behind the quickest.
    rookie = opening_prices(last, pd.Series({("NEW" if k == "ME2" else k): v for k, v in SEAT.items()}))
    assert rookie["AM1"] < rookie["NEW"] <= rookie["ME1"]
    # Ties must not depend on the order of the rows.
    assert price == opening_prices(last.sample(frac=1, random_state=1), entry.sample(frac=1, random_state=2))


def rows(round_, points):
    return [dict(round=round_, asset_id=a, team=t, points=p, points_no_negative=p, race_points=p) for a, t, p in points]


def test_prices_look_back_only_and_follow_the_seat():
    table = pd.DataFrame(
        rows(1, [("A", "T", 30), ("B", "T", 0), ("T", "T", 30)])
        + rows(2, [("A", "T", 30), ("C", "T", 5), ("T", "T", 35)])
        + rows(3, [("A", "T", 30), ("B", "T", 5), ("T", "T", 35)])
    )
    game = price_season(table, {"A": 10.0, "B": 8.0, "T": 20.0}, Rules()).set_index(["round", "asset_id"])
    price = game["price"]
    assert price[1, "A"] == 10.0 and price[2, "A"] == 10.6 and price[3, "A"] == 11.2
    assert price[2, "T"] == 20.3  # dearer assets move in smaller steps
    assert price[2, "C"] == 7.4  # takes over B's seat, at what B had fallen to
    assert price[3, "B"] == 7.4  # back again, at the price B left with
    changed = table.assign(points=np.where(table["round"] >= 2, -99, table["points"]))
    again = price_season(changed, {"A": 10.0, "B": 8.0, "T": 20.0}, Rules()).set_index(["round", "asset_id"])["price"]
    assert again[2].equals(price[2]) and not again[3].equals(price[3])


# ------------------------------------------------------------------------------ leaks


@pytest.fixture(scope="module")
def season():
    """Four rounds of 20 cars; ME2 misses round 3 and SUB drives instead."""
    rng, rules = np.random.default_rng(1), rules_for(20)
    results, stops, scores = [], [], []
    for r in range(1, 5):
        seat = {("SUB" if c == "ME2" and r == 3 else c): t for c, t in SEAT.items()}
        gap = np.arange(20) * 0.1 + rng.normal(0, 0.15, 20)
        order = [list(seat)[i] for i in np.argsort(gap)]
        api = FakeApi(quali=order, race=order, seat=seat)
        scores.append(score_round(api, RACE | {"round": r}, rules, {}))
        place = np.argsort(np.argsort(gap)) + 1.0
        results.append(
            pd.DataFrame(dict(round=r, driver_id=list(seat), team=list(seat.values()), quali_position=place, grid=place,
                              finish=place, started=True, quali_gap_pct=gap - gap.min(), race_gap_pct=gap - gap.min()))
        )  # fmt: skip
        stops.append(pd.DataFrame(dict(round=r, team=TEAMS, driver_id="X", stop_s=2.5)))
    points = pd.concat(scores, ignore_index=True)
    opening = dict(
        zip([*CARS, *TEAMS], [*np.linspace(27, 6, 20).round(1), *np.linspace(29, 6, 10).round(1)], strict=True)
    )
    rounds = pd.DataFrame(
        dict(round=range(1, 5), location=["Suzuka", "Monza", "Baku", "Barcelona"], race_date="2024-05-01",
             is_sprint=[False, True, False, False])
    )  # fmt: skip
    return History(pd.concat(results), pd.concat(stops), price_season(points, opening, rules), rounds), rules


def differences(history, rules, round_):
    a = advice(history, round_, rules, RatingParams(), 200)
    b = advice(scramble(history, round_, rules), round_, rules, RatingParams(), 200)
    return [k for k in a if not np.array_equal(a[k], b[k])]


def test_rounds_checked_for_leaks_cover_the_awkward_ones(season):
    assert rounds_to_check(season[0]) == [1, 2, 3, 4]  # first, Sprint, new driver, last


@pytest.mark.parametrize("round_", [1, 3])
def test_scrambling_the_future_changes_nothing(season, round_):
    assert differences(*season, round_) == []


@pytest.mark.parametrize("table, shows_in", [("game", "price"), ("results", "xp")])
def test_the_leak_check_catches_a_leak(season, monkeypatch, table, shows_in):
    """Slip this round's scores or results in under last round's number, as a bad join would."""
    gate = History.before

    def leaky(self, round_):
        seen, whole = gate(self, round_), getattr(self, table)
        early = whole[whole["round"] == round_].assign(round=round_ - 1)
        rest = getattr(seen, table)
        if table == "game":
            early = early.assign(price=early["asset_id"].map(rest.groupby("asset_id")["price"].last()))
        mixed = pd.concat([rest[rest["round"] != round_ - 1], early], ignore_index=True)
        return replace(seen, **{table: mixed})

    monkeypatch.setattr(History, "before", leaky)
    assert shows_in in differences(*season, 3)


def test_a_season_plays_through_a_missing_driver(season):
    history, rules = season
    table = replay(history, seasons.STRATEGIES["last three scores"], n_sims=200, rules=rules)
    assert len(table) == 4 and np.isfinite(table["points"]).all()


def test_holding_sells_a_second_driver_only_when_the_gap_is_unaffordable():
    tried = []

    class Engine:
        def recommend(self, outlook, team, settings):
            tried.append(settings.max_transfers)
            if settings.max_transfers < 2:
                raise Infeasible("too dear")
            return "a team"

    outlook = SimpleNamespace(rules=Rules())
    assert _fewest_swaps(Engine(), outlook, None, Settings(), 1) == "a team" and tried == [1, 2]
    assert _fewest_swaps(Engine(), outlook, None, Settings(), 3) == "a team" and tried == [1, 2, 3]


# ------------------------------------------------------------------------------ report


def fake_runs(edge):
    rng = np.random.default_rng(0)
    out = []
    for season_ in ("2023", "2024"):
        luck = rng.normal(200, 40, 22)
        for policy in seasons.POLICIES:
            for seed in (1, 2):
                own = luck + rng.normal(0, 5, 22) + (edge if policy == seasons.ENGINE else 0)
                out.append(pd.DataFrame(dict(season=season_, policy=policy, seed=seed, round=range(1, 23), points=own)))
    return pd.concat(out, ignore_index=True)


def test_interval_holds_a_real_edge_and_not_a_missing_one():
    lo, hi = interval(lead_by_round(fake_runs(20), "last three scores"))
    assert 0 < lo < 20 < hi + 3
    lo, hi = interval(lead_by_round(fake_runs(0), "last three scores"))
    assert lo < 1 and hi > -1 and hi - lo < 8
    assert "2023 +" in report(fake_runs(20))


def test_saved_runs_read_back_and_report(tmp_path):
    runs = fake_runs(20).replace({"season": {"2024": "2026 official prices"}})
    files = []
    for season_, rows_ in runs.groupby("season"):
        files.append(tmp_path / f"{season_}.csv")
        rows_.to_csv(files[-1], index=False)
    text = report(seasons.read_runs(files))
    assert text == report(runs)
    assert "2023-2025" in text and "one pick a season" in text


def test_runs_have_their_own_files():
    runs = seasons.all_runs(["2023", "2026 official prices"])
    assert len({r.path for r in runs}) == len(runs) == 2 * (4 * len(seasons.SEEDS) + 1)
    assert Run("2023", "engine, one race ahead", 2).path.name == "2023_engine-one-race-ahead_2.csv"
