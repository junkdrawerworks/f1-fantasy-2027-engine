"""Final Fix on the real grid, and what qualifying says about the race."""

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from dashboard import logic
from engine import cli
from engine.pipeline import Settings
from optimizer.final_fix import FinalFix, Swap, rank_swaps, value_of_waiting
from simulator.field import Overrides
from simulator.pace import learn_from_qualifying
from state.team import TeamStore
from tests.test_dashboard import APP, click

S = Settings(n_sims=1_500)


@pytest.fixture(scope="module")
def grid(engine):
    """The mock's drivers in order of pace."""
    order = engine.field.quali_pace.argsort()
    return {engine.field.drivers[i]: k for k, i in enumerate(order, 1)}


def test_the_race_starts_from_the_real_grid(engine, grid):
    w = engine.simulate_round(4, overrides=Overrides(known_grid=grid), settings=S)
    assert (w.grid == [grid[d] for d in engine.field.drivers]).all()
    with pytest.raises(ValueError, match="missing"):
        engine.simulate_round(4, overrides=Overrides(known_grid={"VER": 1}), settings=S)


def test_swaps_match_a_direct_count(engine, dataset, demo_team, grid):
    w = engine.simulate_round(4, overrides=Overrides(known_grid=grid), settings=S)
    price = np.array([dataset.prices_for(4)[a] for a in dataset.assets])
    swaps = rank_swaps(w, price, lineup=demo_team.lineup, boost="HAM", bank=demo_team.bank)
    drivers = set(dataset.drivers["driver_id"])
    want = {}
    for a in set(demo_team.lineup) & drivers:
        for b in drivers - set(demo_team.lineup):
            i, j = dataset.assets.index(a), dataset.assets.index(b)
            if price[j] <= price[i] + demo_team.bank + 1e-9:
                want[a, b] = (2 if a == "HAM" else 1) * (w.race_points[:, j] - w.race_points[:, i]).mean()
    assert {(s.out, s.into): s.gain for s in swaps} == pytest.approx(want, abs=1e-3)
    assert [s.gain for s in swaps] == sorted((s.gain for s in swaps), reverse=True)
    assert all(s.bank_after >= 0 for s in swaps)


def with_last(grid, driver):
    names = [d for d in sorted(grid, key=lambda d: grid[d]) if d != driver]
    return {d: i for i, d in enumerate([*names, driver], 1)}


def test_a_quick_car_at_the_back_is_a_target_unless_nobody_can_pass(engine, grid):
    """Places gained score, so a quick car starting last is worth having: in 2026 such cars beat
    those starting at the front. Much less so where overtaking is hard."""
    i = engine.field.drivers.index("VER")
    extra = {}
    for round_ in (1, 8):  # Bahrain, Monaco
        front, back = (
            engine.simulate_round(round_, overrides=Overrides(known_grid=g), settings=S).race_points[:, i].mean()
            for g in (grid, with_last(grid, "VER"))
        )
        extra[round_] = back - front
    assert extra[1] > 3 and extra[8] < extra[1] - 3


def test_the_verdict_weighs_today_against_the_rest_of_the_season(engine, demo_team, grid):
    from dataclasses import replace

    rich = replace(demo_team, round=22, bank=30.0)
    early, late = (engine.final_fix(replace(rich, round=r), "HAM", Overrides(known_grid=grid), S) for r in (22, 24))
    assert early.waiting > 0 and late.waiting == 0
    assert late.play and late.text.startswith("Play it")
    other = engine.final_fix(rich, "HAM", Overrides(known_grid=with_last(grid, "HAM")), S)
    assert other.waiting == pytest.approx(early.waiting)  # the future does not depend on today's grid


def test_final_fix_needs_a_grid(engine, demo_team):
    with pytest.raises(ValueError, match="real grid"):
        engine.final_fix(demo_team, "HAM", Overrides(), S)


def test_waiting_is_worth_more_than_the_best_average():
    rng = np.random.default_rng(1)
    draws = [rng.exponential(5, 20_000) for _ in range(6)]
    assert value_of_waiting(draws[:1]) == pytest.approx(draws[0].mean())
    values = [value_of_waiting(draws[:n]) for n in range(7)]
    assert values[0] == 0 and (np.diff(values) > 0).all()
    # Exact for identical exponentials: V <- 5 (v + exp(-v)), with v = V / 5.
    v = 0.0
    for _ in range(6):
        v = v + np.exp(-v)
    assert values[-1] == pytest.approx(5 * v, rel=0.02)


def test_verdicts():
    swap = Swap("A", "B", 6.0, 0.6, 3.0, 9.0, 1.0)
    assert FinalFix((swap,), 4.0).play and not FinalFix((swap,), 8.0).play
    assert "Keep it" in FinalFix((swap,), 8.0).text
    assert not FinalFix((), 0.0).play and "no driver" in FinalFix((), 0.0).text


def test_qualifying_form_carries_into_the_race(engine):
    field = engine.field
    gaps = dict(zip(field.drivers, field.quali_pace.tolist(), strict=True))
    same = learn_from_qualifying(field, Overrides(quali_gap_pct=gaps), 0.16)
    assert np.allclose(same.race_pace, field.race_pace) and (same.pace_sd < field.pace_sd).all()
    i = field.drivers.index("GAS")
    better = learn_from_qualifying(field, Overrides(quali_gap_pct=gaps | {"GAS": gaps["GAS"] - 0.4}), 0.16)
    assert -0.4 < better.race_pace[i] - field.race_pace[i] < -0.2
    crash = learn_from_qualifying(field, Overrides(quali_gap_pct=gaps | {"GAS": 9.0}), 0.16)
    assert crash.race_pace[i] == pytest.approx(field.race_pace[i])


# ------------------------------------------------------------ dashboard and terminal


def test_reading_a_grid():
    assert logic.read_grid("ver, nor\nHAM", ["HAM", "NOR", "VER"]) == {"VER": 1, "NOR": 2, "HAM": 3}
    for text, message in (("VER, NOR", "missing: HAM"), ("VER, NOR, HAM, MSC", "not a driver: MSC"), ("VER, VER, NOR, HAM", "repeated")):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            logic.read_grid(text, ["HAM", "NOR", "VER"])


def test_final_fix_on_the_dashboard(tmp_path, monkeypatch, grid):
    monkeypatch.setenv("F1E_DB", str(tmp_path / "team.sqlite"))
    monkeypatch.setenv("F1E_SIMS", "300")
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    click(at, "Load demo team")
    next(s for s in at.slider if s.label == "Plan ahead (rounds)").set_value(1)
    click(at, "Work out transfers")
    next(s for s in at.selectbox if s.label == "Chip").set_value("final_fix")
    at.run()
    assert not at.exception
    at.text_area[0].set_value("VER, NOR")
    click(at, "Compare swaps")
    assert any("missing" in e.value for e in at.error)
    at.text_area[0].set_value(", ".join(sorted(grid, key=lambda d: grid[d])))
    click(at, "Compare swaps")
    assert any("Gain" in d.value.columns for d in at.dataframe)
    click(at, "Commit this team")
    assert "final_fix" in TeamStore(tmp_path / "team.sqlite").load().chips_used


def test_final_fix_in_the_terminal(engine, demo_team, grid, capsys):
    order = ",".join(sorted(grid, key=lambda d: grid[d]))
    cli.final_fix(engine, demo_team, "HAM", order, None, None, S)
    out = capsys.readouterr().out
    assert "FINAL FIX, round 4" in out and "->" in out
    with pytest.raises(SystemExit, match="--boost"):
        cli.final_fix(engine, demo_team, "VER", order, None, None, S)  # not in the team
    with pytest.raises(SystemExit, match="missing"):
        cli.final_fix(engine, demo_team, "HAM", "VER,NOR", None, None, S)
    with pytest.raises(SystemExit, match="5 drivers"):
        cli.final_fix(engine, demo_team, "HAM", order, "HAM,VER", None, S)
