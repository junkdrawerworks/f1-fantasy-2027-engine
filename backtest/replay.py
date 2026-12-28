"""Play a finished season again, one deadline at a time, and see what the advice was worth.

    python -m backtest.replay --season 2026                # every strategy, whole season
    python -m backtest.replay --season 2026 --windows      # shorter runs from several starts
    python -m backtest.replay --season 2026 --chips        # also plays chips (slow)

Before each round a strategy sees :func:`backtest.snapshot.snapshot` and nothing else; then the
official scores for that round are added up. Needs ``python -m data.history`` first.

What this cannot tell you: one season is one sample. The simulator's constants and the price
formula were also worked out from 2026, so its price forecasts have an advantage here that
they will not have in a new season.
"""

from __future__ import annotations

import argparse
import contextlib
import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.snapshot import snapshot
from data.history import HISTORY_DIR, History, load_history
from engine.pipeline import Engine, Settings
from engine.rules import Rules
from engine.transfers import AUTOPILOT, FINAL_FIX, NO_NEGATIVE
from modeling.ratings import RatingParams
from optimizer.horizon import WeekPlan
from optimizer.milp import Infeasible
from optimizer.recommend import Recommendation
from optimizer.season import Outlook
from simulator.field import Overrides
from state.team import Holding, TeamState, apply_transfers

#: From ``scripts.tune_ratings --seasons 2025``: 2026 played no part in them.
PARAMS_2025 = RatingParams(
    car_start=0.283, driver_start=0.379, car_drift=0.054, driver_drift=0.040, quali_noise=0.465,
    race_noise=0.703, car_race=0.188, driver_race=0.172, weekend_form=0.231,
)  # fmt: skip


@dataclass(frozen=True)
class Strategy:
    """How a player picks. The default is the engine as it advises."""

    settings: Settings = field(default_factory=Settings)
    hits: bool = True  # may pay for transfers beyond the free ones
    hold: bool = False  # keep the first team all season
    form: bool = False  # expect everyone to repeat the average of their last three scores
    chips: bool = False


STRATEGIES = {
    "engine": Strategy(),
    "engine, never a hit": Strategy(hits=False),
    "engine, points only": Strategy(Settings(price_weight=0.0)),
    "engine, one race ahead": Strategy(Settings(horizon=1, price_weight=0.0)),
    "last three scores": Strategy(Settings(horizon=1, price_weight=0.0), form=True),
    "pick once and hold": Strategy(hold=True),
}


@dataclass(frozen=True)
class View:
    """What there was to go on before one round."""

    engine: Engine
    outlook: Outlook


def look(
    history: History,
    round_: int,
    *,
    weeks: int | None,
    n_sims: int,
    params: RatingParams | None,
    rules: Rules | None = None,
    seed: int = Settings.seed,
) -> View:
    engine = Engine(snapshot(history, round_), rules or Rules(), ratings=params)
    settings = Settings(n_sims=n_sims, seed=seed)
    return View(engine, engine.outlook(round_, engine.simulate(round_, settings=settings, weeks=weeks), settings))


def by_form(view: View, round_: int) -> Outlook:
    """The same outlook for someone who goes by the average of the last three scores."""
    seen = view.engine.data.points_history(round_, 3)
    with contextlib.suppress(ValueError):
        if len(seen):
            played = ~np.isnan(seen)
            mean = np.where(played, seen, 0).sum(0) / np.maximum(played.sum(0), 1)
            return replace_xp(view.outlook, mean)
    return replace_xp(view.outlook, view.outlook.price[0])  # nothing yet: go by price


def replace_xp(outlook: Outlook, xp: np.ndarray) -> Outlook:
    table = np.broadcast_to(np.asarray(xp, float), outlook.xp.shape).copy()
    return Outlook(outlook.rules, outlook.weekends, outlook.price, outlook.price_rise_prob, table, table)


def score(table: pd.DataFrame, week: WeekPlan, *, penalty: int, drivers: Iterable[str]) -> float:
    """What a line-up scored, from that round's official points."""
    points = table["points_no_negative"] if week.chip == NO_NEGATIVE else table["points"]
    total = float(points[list(week.scoring_lineup)].sum())
    boost = float(points[week.boost])
    if week.chip == AUTOPILOT:
        boost = max(float(points[d]) for d in week.scoring_lineup if d in set(drivers))
    total += boost - penalty * week.hits
    if week.triple:
        total += 2 * float(points[week.triple])
    return total


def replay(
    history: History,
    strategy: Strategy,
    *,
    first: int = 1,
    last: int | None = None,
    n_sims: int = 2_000,
    params: RatingParams | None = PARAMS_2025,
    rules: Rules | None = None,
    seed: int = Settings.seed,
) -> pd.DataFrame:
    """Points, hits, chips and budget, round by round, from a fresh $100M team in ``first``.
    ``rules`` are 2026's unless given; ``seed`` drives the simulations behind the advice."""
    last = last or int(history.rounds["round"].max())
    season = History(history.results, history.stops, history.game, history.rounds[history.rounds["round"] <= last])
    s = strategy.settings
    team = TeamState(0, first, (), 100.0, 2, first_race=True)
    rows = []
    seats: dict[str, str] = {}  # who each held driver was racing for when bought
    for number in range(first, last + 1):
        weeks = None if strategy.chips else s.horizon
        now = look(season, number, weeks=weeks, n_sims=n_sims, params=params, rules=rules, seed=seed)
        engine, rules = now.engine, now.engine.rules
        listed = dict(engine.data.drivers[["driver_id", "constructor_id"]].to_numpy(str).tolist())
        team = replace(team, holdings=tuple(_still_on_sale(h, seats, listed) for h in team.holdings))
        outlook = by_form(now, number) if strategy.form else now.outlook
        gone = sum(a not in engine.data.assets for a in team.lineup)
        most = 4 if strategy.hits else team.free_transfers
        plan = engine.chip_schedule(outlook, team) if strategy.chips else None
        if strategy.hold:
            rec = _fewest_swaps(engine, outlook, team, s, gone)
        else:
            rec = engine.recommend(outlook, team, replace(s, max_transfers=max(most, gone)), schedule=plan)
        week = rec.best.plan.weeks[0]
        played = next((c for c in rec.chips if c.play_now), None) if strategy.chips else None
        if played:
            week = played.plan.weeks[0]
        drivers = engine.data.drivers["driver_id"].tolist()
        actual = history.game[history.game["round"] == number].set_index("asset_id")
        swap, extra = None, 0.0
        if week.chip == FINAL_FIX:
            swap, extra = _final_fix(engine, history, team, week, actual)
            if swap is None:  # the grid offered nothing better: the chip stays in hand
                week = replace(week, chip=None)
        after, entry = apply_transfers(
            rules,
            team,
            week.scoring_lineup if week.chip == "limitless" else week.lineup,
            engine.prices(team),
            drivers,
            boost=week.boost,
            chip=week.chip,
            triple=week.triple,
            final_fix=swap,
        )
        rows.append(
            {
                "round": number,
                "points": score(actual, week, penalty=rules.transfer_penalty, drivers=drivers) + extra,
                "expected": week.expected_points,
                "hits": entry.hits,
                "transfers": entry.transfers,
                "chip": week.chip or "",
                "budget": round(sum(engine.data.prices_for(number)[a] for a in after.lineup) + after.bank, 1),
                "boost": week.boost,
                "lineup": " ".join(entry.scoring_lineup),
            }
        )
        team = after
        seats = {a: listed[a] for a in team.lineup if a in listed}
    return pd.DataFrame(rows)


def _fewest_swaps(engine: Engine, outlook: Outlook, team: TeamState, settings: Settings, gone: int) -> Recommendation:
    """Replace only who has left. If nobody affordable is on sale, sell one more to pay for it."""
    squad = outlook.rules.n_drivers + outlook.rules.n_constructors
    for most in range(gone, squad):
        with contextlib.suppress(Infeasible):
            return engine.recommend(outlook, team, replace(settings, max_transfers=most))
    return engine.recommend(outlook, team, replace(settings, max_transfers=squad))


def _still_on_sale(held: Holding, seats: dict[str, str], listed: dict[str, str]) -> Holding:
    """A driver who has changed teams is another asset now; ``snapshot`` calls the old one X@TEAM."""
    seat = seats.get(held.asset_id)
    moved = seat is not None and listed.get(held.asset_id) != seat
    return replace(held, asset_id=f"{held.asset_id}@{seat}") if moved else held


def _final_fix(engine: Engine, history: History, team: TeamState, week: WeekPlan, actual: pd.DataFrame):
    """Decide the swap as you would on the day: from the real grid and qualifying gaps."""
    number = team.round
    seen = history.results[history.results["round"] == number].set_index("driver_id")
    cars = list(engine.data.drivers["driver_id"])
    slot = seen["grid"].reindex(cars).astype(float).fillna(99.0)
    grid = {d: int(k) for d, k in zip(cars, slot.rank(method="first"), strict=True)}
    known = seen["quali_gap_pct"].reindex(cars).dropna()
    gaps = dict(zip(map(str, known.index), known.to_numpy(float).tolist(), strict=True))
    locked = replace(team, holdings=tuple(replace(team.holdings[0], asset_id=a) for a in week.lineup), bank=week.bank)
    fix = engine.final_fix(locked, week.boost, Overrides(known_grid=grid, quali_gap_pct=gaps), Settings(n_sims=2_000))
    if not fix.swaps or fix.swaps[0].gain <= 0:
        return None, 0.0
    best = fix.swaps[0]
    times = 2 if best.out == week.boost else 1
    out, into = actual["race_points"].reindex([best.out, best.into]).to_numpy(float)
    return (best.out, best.into), times * float(into - out)


def average_player(history: History, first: int = 1, last: int | None = None) -> pd.Series:
    """What the average team in the official game scored each round, before hits and chips:
    every asset's points times the share of teams that had it (and that boosted it)."""
    game = history.game[history.game["round"].between(first, last or 99)]
    share = (game["picked_pct"] + game["boosted_pct"]) / 100
    return (share * game["points"]).groupby(game["round"]).sum()


# --------------------------------------------------------------------- the comparison


@lru_cache(maxsize=4)
def _history(folder: Path) -> History:
    return load_history(folder)


def _run(folder: Path, name: str, strategy: Strategy, first: int, last: int, n_sims: int) -> pd.DataFrame:
    from engine.cli import quiet_solver

    with quiet_solver():
        table = replay(_history(folder), strategy, first=first, last=last, n_sims=n_sims)
    return table.assign(strategy=name, start=first)


def compare(
    folder: Path, spans: list[tuple[int, int]], strategies: dict[str, Strategy] | None = None, *, n_sims: int = 2_000
) -> pd.DataFrame:
    jobs = [(folder, name, s, a, b, n_sims) for name, s in (strategies or STRATEGIES).items() for a, b in spans]
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    # "spawn": a forked copy of a process whose solver has threads running can hang.
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1), mp_context=get_context("spawn")) as pool:
        return pd.concat(pool.map(_run, *zip(*jobs, strict=True)), ignore_index=True)


def summarise(runs: pd.DataFrame, history: History) -> pd.DataFrame:
    """A row per strategy: points a round, against the average player over the same rounds."""
    average = average_player(history)
    runs = runs.assign(lead=runs["points"] - runs["round"].map(average))
    table = runs.groupby("strategy", sort=False).agg(
        points=("points", "mean"), lead=("lead", "mean"), expected=("expected", "mean"),
        hits=("hits", "mean"), transfers=("transfers", "mean"),
    )  # fmt: skip
    end = runs.sort_values("round").groupby(["strategy", "start"])["budget"].last()
    table["final_budget"] = end.groupby("strategy").mean()
    totals = runs.groupby(["strategy", "start"])["lead"].mean().unstack()
    table["worst_start"], table["best_start"] = totals.min(axis=1), totals.max(axis=1)
    return table.sort_values("points", ascending=False).round(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--sims", type=int, default=2_000)
    parser.add_argument("--windows", action="store_true", help="10-round runs from several starting rounds")
    parser.add_argument("--chips", action="store_true")
    parser.add_argument("--out", type=Path, help="save every round of every run as CSV")
    args = parser.parse_args()
    folder = HISTORY_DIR / str(args.season)
    try:
        history = _history(folder)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if history.game.empty:
        raise SystemExit("That season was saved without the game's prices and scores, so it cannot be replayed")
    last = int(history.rounds["round"].max())
    spans = [(a, a + 9) for a in range(1, last - 8, 2)] if args.windows else [(1, last)]
    chosen = STRATEGIES | ({"engine, with chips": Strategy(chips=True)} if args.chips else {})
    runs = compare(folder, spans, chosen, n_sims=args.sims)
    if args.out:
        runs.to_csv(args.out, index=False)
    print(f"Points a round. The average player scored {average_player(history).mean():.1f}, before hits and chips.")
    print(summarise(runs, history).to_string())


if __name__ == "__main__":
    main()
