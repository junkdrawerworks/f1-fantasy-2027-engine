"""Turning simulations into optimizer inputs, and what a chip is worth in each round."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial

import numpy as np

from engine.pricing import simulate_price_paths
from engine.rules import Rules
from engine.transfers import (
    AUTOPILOT,
    CHIPS,
    FINAL_FIX,
    LIMITLESS,
    NO_NEGATIVE,
    TRIPLE,
    WILDCARD,
    next_free_transfers,
)
from optimizer.horizon import HorizonProblem, Plan, WeekPlan, solve_horizon
from optimizer.milp import Model, solve_all
from simulator.weekend import WeekendResult

Progress = Callable[[float], None]
SEASON_GAP = 2e-3


@dataclass
class Outlook:
    """Everything the optimizer needs about the rounds still to come."""

    rules: Rules
    weekends: list[WeekendResult]
    price: np.ndarray  # (T + 1, A) expected
    price_rise_prob: np.ndarray  # (A,) chance the next move is up
    xp: np.ndarray  # (T, A), risk-adjusted if asked for
    xp_no_negative: np.ndarray
    assets: tuple[str, ...] = field(init=False)
    n_drivers: int = field(init=False)
    rounds: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        self.assets = self.weekends[0].assets
        self.n_drivers = self.weekends[0].grid.shape[1]
        self.rounds = tuple(w.race.round for w in self.weekends)

    @classmethod
    def build(
        cls,
        rules: Rules,
        weekends: list[WeekendResult],
        price_now: np.ndarray,
        history: np.ndarray,
        *,
        risk_aversion: float = 0.0,
        price_sims: int = 2_000,
    ) -> Outlook:
        """``history`` is ``(H, A)`` past points. ``risk_aversion`` docks each asset that many
        points per point of downside deviation (how far its bad weekends fall below its mean)."""
        n = min(price_sims, len(weekends[0].points))
        points = np.stack([w.points[:n] for w in weekends])
        paths = simulate_price_paths(rules, price_now, points, history)

        def adjusted(name: str) -> np.ndarray:
            rows = []
            for w in weekends:
                values = getattr(w, name)
                mean = values.mean(0)
                below = np.minimum(values - mean, 0)
                rows.append(mean - risk_aversion * np.sqrt((below**2).mean(0)))
            return np.array(rows, dtype=float)

        price = paths.mean(1, dtype=float)
        price[0] = price_now  # exact: today's budget is checked to the last $0.1M
        return cls(
            rules=rules,
            weekends=weekends,
            price=price,
            price_rise_prob=(paths[1] > paths[0] + 0.05).mean(0),
            xp=adjusted("points"),
            xp_no_negative=adjusted("points_no_negative"),
        )

    def problem(self, start: int = 0, weeks: int | None = None, **kw) -> HorizonProblem:
        """A horizon problem over ``weeks`` rounds from ``start``."""
        end = len(self.rounds) if weeks is None else min(len(self.rounds), start + weeks)
        return HorizonProblem(
            rules=self.rules,
            assets=self.assets,
            n_drivers_pool=self.n_drivers,
            rounds=self.rounds[start:end],
            xp=self.xp[start:end],
            xp_no_negative=self.xp_no_negative[start:end],
            price=self.price[start : end + 1],
            **kw,
        )

    # ------------------------------------------------------------------ chip values

    def indices(self, ids) -> list[int]:
        return [self.assets.index(a) for a in ids]

    def triple_gain(self, week: int, lineup) -> float:
        """3x on the best driver, with the 2x moved to the next one."""
        top = np.sort([self.xp[week, i] for i in self.indices(lineup) if i < self.n_drivers])[::-1]
        return float(top[0] + top[1])  # 3a + 2b - (2a + b)

    def no_negative_gain(self, week: int, lineup, boost: str) -> float:
        idx = [*self.indices(lineup), self.assets.index(boost)]
        return float((self.xp_no_negative[week, idx] - self.xp[week, idx]).sum())

    def autopilot_gain(self, week: int, lineup, boost: str) -> float:
        """How much the best driver on the day beats the one you would have boosted."""
        points = self.weekends[week].points
        drivers = [i for i in self.indices(lineup) if i < self.n_drivers]
        return float((points[:, drivers].max(1) - points[:, self.assets.index(boost)]).mean())

    def final_fix_gain(self, week: int, lineup, boost: str, bank: float) -> float:
        """Value of one driver swap made once the grid is known, for the Grand Prix only."""
        return float(self.final_fix_draws(week, lineup, boost, bank).mean())

    def final_fix_draws(self, week: int, lineup, boost: str, bank: float) -> np.ndarray:
        """``(N,)``: what the best swap is expected to gain, for each simulated grid.

        Expected race points given the grid are read off the simulations themselves, from
        each driver's own starting slot.
        """
        weekend = self.weekends[week]
        after_grid = _race_points_given_grid(weekend)
        price = self.price[week]
        held = [i for i in self.indices(lineup) if i < self.n_drivers]
        best = np.zeros(len(after_grid))
        for i in held:
            can_pay = [j for j in range(self.n_drivers) if j not in held and price[j] <= price[i] + bank + 1e-9]
            if can_pay:
                times = 2.0 if self.assets[i] == boost else 1.0
                best = np.maximum(best, times * (after_grid[:, can_pay].max(1) - after_grid[:, i]))
        return best


def _race_points_given_grid(weekend: WeekendResult, bins: int = 12) -> np.ndarray:
    n_d = weekend.grid.shape[1]
    out = np.empty_like(weekend.race_points[:, :n_d])
    for a in range(n_d):
        key = weekend.grid[:, a]
        slot = np.digitize(key, np.quantile(key, np.linspace(0, 1, bins + 1)[1:-1]))
        count = np.bincount(slot, minlength=bins)
        mean = np.bincount(slot, weekend.race_points[:, a], minlength=bins) / np.maximum(count, 1)
        out[:, a] = mean[slot]
    return out


# ------------------------------------------------------------------- budget value


def budget_value(outlook: Outlook, *, budget: float, rounds_left: int, start: int = 0) -> float:
    """What one more $M is worth in points over ``rounds_left`` races.

    The shadow price is measured, not assumed: how the best possible team improves with the
    budget, for a typical remaining round.
    """
    if rounds_left <= 0:
        return 0.0
    typical = outlook.xp[start:].mean(0, keepdims=True)
    price = np.repeat(outlook.price[start : start + 1], 2, axis=0)

    def best(cap: float) -> float:
        problem = HorizonProblem(
            rules=outlook.rules,
            assets=outlook.assets,
            n_drivers_pool=outlook.n_drivers,
            rounds=(0,),
            xp=typical,
            xp_no_negative=typical,
            price=price,
            lineup=(),
            bank=cap,
            free_transfers=0,
            first_race=True,
            carry_value=0.0,
        )
        return solve_horizon(problem).expected_points

    # Budgets are lumpy (one more $M often buys nothing by itself), so take the average slope
    # over a wide band. And a team cannot be rebuilt around new money at once: count two thirds.
    slope = (best(budget + 10) - best(budget - 10)) / 20
    return max(0.0, slope) * rounds_left * 2 / 3


# ------------------------------------------------------------------ season chip plan


@dataclass(frozen=True)
class ChipSchedule:
    """``gain[chip][i]`` is the points chip adds if played in ``rounds[i]`` (NaN: not allowed)."""

    rounds: tuple[int, ...]
    gain: dict[str, np.ndarray]
    assignment: dict[str, int]  # chip -> round
    baseline: Plan  # the season path with no chips
    with_chips: Plan  # the season path with the schedule played

    @property
    def total_gain(self) -> float:
        return self.with_chips.expected_points - self.baseline.expected_points

    def reserve(self, chip: str, after: int) -> float:
        """The best a chip can do from week index ``after`` on: the bar for using it sooner."""
        later = self.gain[chip][after:]
        return float(np.nanmax(later)) if np.isfinite(later).any() else 0.0


def schedule_chips(
    outlook: Outlook,
    *,
    lineup: tuple[str, ...],
    bank: float,
    free_transfers: int,
    first_race: bool,
    available: tuple[str, ...],
    window: int = 3,
    departed: int = 0,
    progress: Progress | None = None,
) -> ChipSchedule:
    """Place each remaining chip in the season, at most one a round.

    1. Plan the rest of the season without chips, in rolling windows.
    2. Value every chip in every round along that path. Wildcard and Limitless are worth what
       the model scores with them minus without; the others are read from the simulations.
    3. Choose rounds with an assignment MILP, then replay the season with the schedule in
       place, so the total includes how the chips interact.
    """
    n_weeks = len(outlook.rounds)
    state = dict(lineup=lineup, bank=bank, free_transfers=free_transfers, first_race=first_race, departed=departed)
    value_per_m = budget_value(outlook, budget=100.0, rounds_left=1)
    walk = partial(rolling_plan, outlook, state, window=window, value_per_m=value_per_m)
    windows: list[Plan] = []
    baseline = walk({}, keep=windows, progress=_part(progress, 0.0, 0.4))
    gain = {c: np.full(n_weeks, np.nan) for c in CHIPS if c in available}
    jobs, slots = [], []
    for t in range(n_weeks):
        week = baseline.weeks[t]
        first = first_race and t == 0
        if TRIPLE in gain:
            gain[TRIPLE][t] = outlook.triple_gain(t, week.lineup)
        if NO_NEGATIVE in gain:
            gain[NO_NEGATIVE][t] = outlook.no_negative_gain(t, week.lineup, week.boost)
        if AUTOPILOT in gain:
            gain[AUTOPILOT][t] = outlook.autopilot_gain(t, week.lineup, week.boost)
        if first:
            continue  # the others unlock after one full weekend
        if FINAL_FIX in gain:
            gain[FINAL_FIX][t] = outlook.final_fix_gain(t, week.lineup, week.boost, week.bank)
        for chip in (WILDCARD, LIMITLESS):
            if chip in gain:
                problem = outlook.problem(
                    t,
                    window,
                    **_state_before(baseline, state, t),
                    budget_value=value_per_m * max(0, n_weeks - t - window),
                    chip_fixed={chip: 0},
                )
                jobs.append(partial(solve_horizon, problem, gap=SEASON_GAP))
                slots.append((chip, t))
    for (chip, t), played in zip(slots, solve_all(jobs), strict=True):
        if played is not None:
            gain[chip][t] = played.objective - windows[t].objective
    if progress:
        progress(0.6)
    chosen = assign_chips(gain)
    played = walk(chosen, progress=_part(progress, 0.6, 1.0))
    return ChipSchedule(
        rounds=outlook.rounds,
        gain=gain,
        assignment={c: outlook.rounds[t] for c, t in chosen.items()},
        baseline=baseline,
        with_chips=played,
    )


def assign_chips(gain: dict[str, np.ndarray]) -> dict[str, int]:
    """Best one-chip-a-round placement: chip -> week index. A chip that never helps is kept."""
    if not gain:
        return {}
    table = np.array([gain[c] for c in gain])
    allowed = np.isfinite(table)
    m = Model()
    z = m.var(table.shape, hi=allowed.astype(float), gain=np.where(allowed, table, 0.0))
    for c in range(len(table)):
        m.add([(1, z[c])], hi=1)
    for t in range(table.shape[1]):
        m.add([(1, z[:, t])], hi=1)
    values, _ = m.solve()
    return {
        chip: int(np.argmax(values[z[c]]))
        for c, chip in enumerate(gain)
        if values[z[c]].max() > 0.5 and np.nanmax(gain[chip]) > 0
    }


def rolling_plan(
    outlook: Outlook,
    state: dict,
    chips: dict[str, int],
    *,
    window: int,
    value_per_m: float,
    keep: list[Plan] | None = None,
    progress: Progress | None = None,
) -> Plan:
    """Walk the season: solve ``window`` weeks, commit the first, move on. Each window's own
    plan is appended to ``keep``."""
    n_weeks = len(outlook.rounds)
    now = dict(state)
    weeks = []
    for t in range(n_weeks):
        inside = {c: k - t for c, k in chips.items() if t <= k < min(t + window, n_weeks)}
        constant = {c: np.zeros(min(window, n_weeks - t)) for c in inside if c in (AUTOPILOT, FINAL_FIX)}
        plan = solve_horizon(
            outlook.problem(
                t,
                window,
                **now,
                chip_fixed=inside,
                chip_constant=constant,
                budget_value=value_per_m * max(0, n_weeks - t - window),
            ),
            gap=SEASON_GAP,
        )
        if keep is not None:
            keep.append(plan)
        if progress:
            progress((t + 1) / n_weeks)
        week = plan.weeks[0]
        if week.chip == AUTOPILOT:
            extra = outlook.autopilot_gain(t, week.lineup, week.boost)
            week = replace(week, expected_points=week.expected_points + extra)
        elif week.chip == FINAL_FIX:
            extra = outlook.final_fix_gain(t, week.lineup, week.boost, week.bank)
            week = replace(week, expected_points=week.expected_points + extra)
        weeks.append(week)
        now = _state_after(outlook.rules, week, first_race=now["first_race"])
    last = weeks[-1]
    end = float(outlook.price[-1, outlook.indices(last.lineup)].sum() + last.bank)
    return Plan(tuple(weeks), sum(w.expected_points for w in weeks), end)


def _part(progress: Progress | None, start: float, end: float) -> Progress | None:
    return None if progress is None else lambda f: progress(start + (end - start) * f)


def _state_after(rules: Rules, week: WeekPlan, *, first_race: bool) -> dict:
    free = next_free_transfers(rules, len(week.buys), week.free_transfers, week.chip, first_race=first_race)
    return dict(lineup=week.lineup, bank=week.bank, free_transfers=free, first_race=False)


def _state_before(plan: Plan, start: dict, t: int) -> dict:
    if t == 0:
        return dict(start)
    return dict(
        lineup=plan.weeks[t - 1].lineup,
        bank=plan.weeks[t - 1].bank,
        free_transfers=plan.weeks[t].free_transfers,
        first_race=False,
    )
