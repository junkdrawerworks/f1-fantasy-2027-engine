"""The saved team: what a commit changes, and everything the game would not allow."""

from dataclasses import replace

import pytest

from engine.rules import Rules
from engine.transfers import AUTOPILOT, CHIPS, FINAL_FIX, LIMITLESS, TRIPLE, WILDCARD
from state.team import Holding, StateError, TeamState, TeamStore, apply_transfers, dump_state, parse_state

R = Rules()
DRIVERS = [f"D{i}" for i in range(1, 11)]
PRICES = {d: 10.0 + i for i, d in enumerate(DRIVERS)} | {"C1": 20.0, "C2": 15.0, "C3": 18.0}
TEAM = ("D1", "D2", "D3", "D4", "D5", "C1", "C2")


@pytest.fixture
def state():
    holdings = tuple(Holding(a, PRICES[a] - 0.5, 1) for a in TEAM)
    return TeamState(season=2027, round=4, holdings=holdings, bank=3.0, free_transfers=2)


def swap(*moves):
    out = dict(moves)
    return tuple(out.get(a, a) for a in TEAM)


def commit(state, lineup=TEAM, **kw):
    return apply_transfers(R, state, lineup, PRICES, DRIVERS, **{"boost": lineup[1], **kw})


def test_valuation(state):
    assert state.sell_value(PRICES) == 60 + 35
    assert state.budget(PRICES) == 98
    assert set(state.profit(PRICES).values()) == {0.5}


def test_hold_rolls_the_round_and_carries_one_transfer(state):
    after, entry = commit(state)
    assert (after.round, after.free_transfers, after.bank) == (5, 3, 3.0)
    assert (entry.transfers, entry.hits, entry.buys, entry.sells) == (0, 0, (), ())
    again, _ = commit(after)
    assert again.free_transfers == 3  # still only one carried


def test_transfer_moves_cash_and_keeps_old_purchase_prices(state):
    after, entry = commit(state, swap(("D5", "D7")))
    assert after.bank == pytest.approx(3 + 14 - 16) and after.free_transfers == 3
    held = {h.asset_id: h for h in after.holdings}
    assert held["D7"] == Holding("D7", 16.0, 4)  # bought at today's price, this round
    assert held["D1"] == Holding("D1", 9.5, 1)
    assert entry.buys == ("D7",) and entry.sells == ("D5",)


def test_third_transfer_costs_a_hit(state):
    after, entry = commit(replace(state, bank=20.0), swap(("D1", "D6"), ("D2", "D7"), ("D3", "D8")))
    assert entry.hits == 1 and after.free_transfers == 2


def test_carried_transfer_covers_a_third_move(state):
    rich = replace(state, bank=20.0, free_transfers=3)
    after, entry = commit(rich, swap(("D1", "D6"), ("D2", "D7"), ("D3", "D8")))
    assert entry.hits == 0 and after.free_transfers == 2


def test_budget_cap_to_the_tenth(state):
    exact = replace(state, bank=2.0)
    assert commit(exact, swap(("D5", "D7")))[0].bank == 0
    with pytest.raises(StateError, match=r"Over budget by \$0\.1M"):
        commit(replace(state, bank=1.9), swap(("D5", "D7")))


def test_selling_uses_the_market_price_not_the_purchase_price(state):
    up = {**PRICES, "D5": 16.0}
    after, _ = apply_transfers(R, replace(state, bank=0.0), swap(("D5", "D7")), up, DRIVERS, boost="D1")
    assert after.bank == 0


def test_wildcard(state):
    lineup = ("D6", "D2", "D3", "D4", "D7", "C1", "C2")
    after, entry = commit(replace(state, bank=20.0, free_transfers=1), lineup, chip=WILDCARD)
    assert entry.hits == 0 and entry.transfers == 2
    assert after.lineup == lineup and after.chips_used == {WILDCARD: 4} and after.free_transfers == 2


def test_limitless_ignores_the_budget_and_gives_the_team_back(state):
    dream = ("D6", "D7", "D8", "D9", "D10", "C1", "C3")
    after, entry = commit(state, dream, chip=LIMITLESS)
    assert entry.scoring_lineup == dream and entry.hits == 0
    assert after.holdings == state.holdings and after.bank == state.bank and after.free_transfers == 2


def test_final_fix_counts_for_one_race_only(state):
    after, entry = commit(state, chip=FINAL_FIX, final_fix=("D5", "D7"))
    assert "D7" in entry.scoring_lineup and "D5" not in entry.scoring_lineup
    assert after.lineup == TEAM and after.bank == state.bank and entry.transfers == 0


@pytest.mark.parametrize(
    "kw, message",
    [
        (dict(chip=FINAL_FIX), "Name the swap"),
        (dict(final_fix=("D5", "D7")), "Name the swap"),
        (dict(chip=FINAL_FIX, final_fix=("D5", "C3")), "one driver"),
        (dict(chip=FINAL_FIX, final_fix=("D5", "D4")), "one driver"),
        (dict(chip=FINAL_FIX, final_fix=("C1", "C3")), "one driver"),
        (dict(chip=FINAL_FIX, final_fix=("D5", "D10")), "Not enough budget"),
        (dict(boost="C1"), "2x Boost must go to a driver"),
        (dict(boost="D9"), "2x Boost must go to a driver"),
        (dict(chip=TRIPLE), "Name a 3x driver"),
        (dict(triple="D1"), "Name a 3x driver"),
        (dict(chip=TRIPLE, triple="D2", boost="D2"), "other than the 2x"),
    ],
)
def test_moves_the_game_refuses(state, kw, message):
    with pytest.raises(StateError, match=message):
        commit(state, **kw)


@pytest.mark.parametrize(
    "lineup, message",
    [
        (TEAM[:-1], "5 drivers and 2 constructors"),
        (("D1", "D2", "D3", "D4", "C3", "C1", "C2"), "5 drivers and 2 constructors"),
        (("D1", "D1", "D3", "D4", "D5", "C1", "C2"), "twice"),
        (("D1", "D2", "D3", "D4", "D99", "C1", "C2"), "drivers"),
    ],
)
def test_teams_the_game_refuses(state, lineup, message):
    with pytest.raises(StateError, match=message):
        commit(state, lineup)


def test_a_chip_is_used_once(state):
    after, _ = commit(state, chip=AUTOPILOT)
    with pytest.raises(StateError, match="Autopilot has already been used"):
        commit(after, chip=AUTOPILOT)
    assert AUTOPILOT not in after.chips_left(CHIPS)
    by_hand = replace(state, chips_used={AUTOPILOT: 0})  # round not known
    with pytest.raises(StateError, match="already been used"):
        commit(by_hand, chip=AUTOPILOT)


def test_first_race(state):
    new = TeamState(2027, 1, (), 100.0, 0, first_race=True)
    after, entry = commit(new)
    assert entry.transfers == 7 and entry.hits == 0
    assert after.bank == 5.0 and after.free_transfers == 2 and not after.first_race
    with pytest.raises(StateError, match="not available yet"):
        commit(new, chip=WILDCARD)
    with pytest.raises(StateError, match="Over budget"):
        commit(replace(new, bank=94.9))


def test_missing_price_is_explained(state):
    with pytest.raises(StateError, match="No current price for C2"):
        apply_transfers(R, state, TEAM, {k: v for k, v in PRICES.items() if k != "C2"}, DRIVERS, boost="D1")


# ---------------------------------------------------------------------------- storage


def test_json_round_trip(state):
    full = replace(state, chips_used={WILDCARD: 3})
    assert parse_state(dump_state(full)) == full


def test_store_commit_history_and_undo(tmp_path, state):
    store = TeamStore(tmp_path / "team.sqlite")
    assert store.load() is None
    with pytest.raises(StateError, match="Set up"):
        store.commit(R, TEAM, PRICES, DRIVERS, boost="D1")
    store.save(state)
    assert store.load() == state
    five, _ = store.commit(R, swap(("D5", "D7")), PRICES, DRIVERS, boost="D1", expected_points=181.5)
    six, _ = store.commit(R, five.lineup, PRICES, DRIVERS, boost="D2", chip=TRIPLE, triple="D1")
    assert TeamStore(tmp_path / "team.sqlite").load() == six  # survives a restart
    assert [h.round for h in store.history()] == [4, 5]
    assert store.history()[0].expected_points == 181.5 and store.history()[0].buys == ("D7",)

    store.record_points(4, 201)
    assert store.history()[0].actual_points == 201
    with pytest.raises(StateError, match="never committed"):
        store.record_points(9, 1)

    assert store.undo() == five == store.load()  # the chip comes back too
    assert store.undo() == state == store.load()
    with pytest.raises(StateError, match="Nothing to undo"):
        store.undo()


def test_refused_commit_changes_nothing(tmp_path, state):
    store = TeamStore(tmp_path / "t.sqlite")
    store.save(state)
    with pytest.raises(StateError):
        store.commit(R, swap(("D5", "D10")), PRICES, DRIVERS, boost="D1")
    assert store.load() == state and store.history() == []


def test_optimizer_and_state_agree_on_the_books(outlook, demo_team, dataset):
    """Commit the optimizer's plan and get its bank, hits and allowance back."""
    from optimizer.horizon import solve_horizon

    for k in range(5):
        p = outlook.problem(0, 2, lineup=demo_team.lineup, bank=demo_team.bank, free_transfers=2, transfers_now=k)
        now, following = solve_horizon(p, gap=1e-3).weeks
        after, entry = apply_transfers(
            R, demo_team, now.lineup, dataset.prices_for(4), dataset.drivers["driver_id"], boost=now.boost
        )
        assert after.bank == pytest.approx(now.bank, abs=1e-6)
        assert entry.hits == now.hits == max(0, k - 2)
        assert after.free_transfers == following.free_transfers or following.free_transfers == 2
