"""Transfer allowance, hits, carry-over, and the price model."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.pricing import points_needed, price_step, simulate_price_paths
from engine.rules import Rules, load_rules
from engine.transfers import (
    AUTOPILOT,
    FINAL_FIX,
    LIMITLESS,
    NO_NEGATIVE,
    TRIPLE,
    WILDCARD,
    chip_available,
    hits,
    net_transfers,
    next_free_transfers,
)

R = Rules()


@pytest.mark.parametrize(
    "made, free, cost", [(0, 2, 0), (1, 2, 0), (2, 2, 0), (3, 2, 1), (3, 3, 0), (4, 3, 1), (7, 2, 5)]
)
def test_hits(made, free, cost):
    assert hits(made, free) == cost


@pytest.mark.parametrize(
    "made, free, expected",
    [
        (0, 2, 3),  # one of the two carries, not both
        (1, 2, 3),
        (2, 2, 2),
        (3, 2, 2),  # a hit leaves nothing to carry, and no debt either
        (0, 3, 3),  # carry-overs do not accumulate
        (1, 3, 3),
        (2, 3, 3),
        (3, 3, 2),
    ],
)
def test_free_transfer_rollover(made, free, expected):
    assert next_free_transfers(R, made, free) == expected


def test_wildcard_and_limitless_are_free_of_hits():
    assert hits(7, 2, WILDCARD) == hits(7, 2, LIMITLESS) == 0


@pytest.mark.parametrize("chip", [TRIPLE, NO_NEGATIVE, AUTOPILOT, FINAL_FIX])
def test_other_chips_do_not_excuse_hits(chip):
    assert hits(3, 2, chip) == 1


def test_limitless_carries_nothing():
    assert next_free_transfers(R, 0, 3, LIMITLESS) == 2


def test_wildcard_carry_is_a_rule_setting():
    assert next_free_transfers(R, 0, 3, WILDCARD) == 2
    assert next_free_transfers(Rules(wildcard_carry=1), 5, 2, WILDCARD) == 3


def test_first_race_is_unlimited_then_two():
    assert hits(7, 0, first_race=True) == 0
    assert next_free_transfers(R, 7, 0, first_race=True) == 2


def test_only_the_net_change_counts():
    team = ["A", "B", "C"]
    assert net_transfers(team, ["C", "B", "A"]) == 0
    assert net_transfers(team, ["A", "B", "D"]) == 1


def test_chip_availability():
    for chip in (WILDCARD, LIMITLESS, FINAL_FIX):
        assert not chip_available(chip, (), first_race=True)
    for chip in (TRIPLE, NO_NEGATIVE, AUTOPILOT):
        assert chip_available(chip, (), first_race=True)
    assert not chip_available(TRIPLE, (TRIPLE,), first_race=False)


# --------------------------------------------------------------------------- prices


@pytest.mark.parametrize(
    "price, average, step",
    [
        (10.0, 12.0, 0.6), (10.0, 11.99, 0.2), (10.0, 9.0, 0.2), (10.0, 8.99, -0.2),
        (10.0, 6.0, -0.2), (10.0, 5.99, -0.6), (10.0, -20.0, -0.6),
        (20.0, 24.0, 0.3), (20.0, 18.0, 0.1), (20.0, 12.0, -0.1), (20.0, 11.0, -0.3),
        (18.4, 40.0, 0.6), (18.5, 40.0, 0.3),
    ],
)  # fmt: skip
def test_price_tiers(price, average, step):
    assert price_step(R, price, average) == pytest.approx(step)


def test_price_floor_and_ceiling():
    assert 3.2 + price_step(R, 3.2, -10) == pytest.approx(3.0)
    assert 33.9 + price_step(R, 33.9, 200) == pytest.approx(34.0)
    assert price_step(R, 34.0, 200) == 0


def test_price_model_reproduces_official_2026_prices():
    """Seven assets over the whole 2026 season, prices and points from the official feed."""
    table = pd.read_csv(Path(__file__).parent / "official_2026_sample.csv", comment="#")
    checked = 0
    for asset, rows in table.groupby("asset_id"):
        price, points = rows["price"].to_numpy(), rows["points"].to_numpy(float)
        for t in range(1, len(rows)):
            expected = price[t - 1] + price_step(R, price[t - 1], points[max(0, t - 3) : t].mean())
            if (asset, t + 1) == ("GAS", 9):
                continue  # the feed's round-8 score was amended after prices were set
            assert expected == pytest.approx(price[t]), f"{asset} round {t + 1}"
            checked += 1
    assert checked == 7 * 22 - 1


def test_points_needed_round_trips_through_the_price_step():
    needed = points_needed(R, 12.0, [10, 14])
    for step, points in needed.items():
        if np.isfinite(points):
            assert price_step(R, 12.0, (24 + points) / 3) == pytest.approx(step)


def test_price_paths_use_history_and_a_three_round_window():
    points = np.full((3, 1, 1), 30.0)
    paths = simulate_price_paths(R, np.array([10.0]), points, np.array([[-60.0], [0.0]]))
    # Averages: (-60+0+30)/3 = -10, (0+30+30)/3 = 20, 30.
    assert paths[:, 0, 0] == pytest.approx([10.0, 9.4, 10.0, 10.6])


def test_price_paths_skip_rounds_an_asset_missed():
    paths = simulate_price_paths(R, np.array([10.0]), np.full((1, 1, 1), 12.0), np.array([[np.nan], [12.0]]))
    assert paths[1, 0, 0] == pytest.approx(10.6)


# ---------------------------------------------------------------------------- rules


def test_rule_overrides(tmp_path):
    file = tmp_path / "rules.yaml"
    file.write_text("cost_cap: 105\npit_tiers: [[2.0, 25], [3.0, 5]]\n")
    rules = load_rules(file)
    assert rules.cost_cap == 105 and rules.pit_tiers == ((2.0, 25), (3.0, 5)) and rules.race_nc == -20


def test_unknown_rule_is_an_error(tmp_path):
    file = tmp_path / "rules.yaml"
    file.write_text("cost_cpa: 105\n")
    with pytest.raises(ValueError, match="cost_cpa"):
        load_rules(file)
