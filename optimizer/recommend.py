"""This week's decision: hold, or make 1, 2, 3+ transfers; whether a hit pays; chips now."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from engine.transfers import AUTOPILOT, CHIP_NAMES, FINAL_FIX, LOCKED_FIRST_RACE
from optimizer.horizon import Plan, solve_horizon
from optimizer.milp import Infeasible, solve_all
from optimizer.season import ChipSchedule, Outlook, budget_value

#: Relative optimality gap: about one point over a four-week horizon.
GAP = 1e-3


@dataclass(frozen=True)
class TransferPlan:
    n_transfers: int
    plan: Plan
    hit_cost: int
    xp_now: float  # this round, before the hit
    delta_xp_now: float  # net of the hit, against holding
    xp_horizon: float  # all weeks of the horizon, net of hits
    delta_xp_horizon: float
    value: float  # what plans are ranked on: discounted points + value of budget
    delta_value: float
    price_change_now: float  # expected change in team value after this round, $M
    delta_budget: float  # expected team value + bank at the end of the horizon, vs holding
    bank_after: float
    p_beats_hold: float  # over the horizon, on common simulated weekends

    @property
    def buys(self):
        return self.plan.weeks[0].buys

    @property
    def sells(self):
        return self.plan.weeks[0].sells

    @property
    def boost(self):
        return self.plan.weeks[0].boost

    @property
    def is_new_team(self) -> bool:
        return self.n_transfers == len(self.plan.weeks[0].lineup)

    @property
    def label(self) -> str:
        if self.is_new_team:
            return "New team"
        return "Hold" if self.n_transfers == 0 else f"{self.n_transfers} transfer" + "s" * (self.n_transfers > 1)


@dataclass(frozen=True)
class HitVerdict:
    justified: bool
    best_free: TransferPlan
    best_hit: TransferPlan
    gross_gain: float  # points gained over the horizon before paying for the hit
    cost: int
    net_value: float  # change in the ranking value, budget included
    breakeven_round: int | None  # first round by which the hit has paid for itself
    p_pays_off: float

    @property
    def text(self) -> str:
        verb = "Take" if self.justified else "Do not take"
        when = (
            f"pays for itself by round {self.breakeven_round}"
            if self.breakeven_round
            else "does not pay for itself inside the horizon"
        )
        return (
            f"{verb} the -{self.cost}. Against the best plan without a hit, {self.best_hit.label} changes "
            f"points over the horizon by {self.gross_gain:+.1f} before the hit and overall value by "
            f"{self.net_value:+.1f} after it. It {when}, and comes out ahead in "
            f"{self.p_pays_off:.0%} of simulations."
        )


@dataclass(frozen=True)
class ChipOption:
    chip: str
    plan: Plan
    gain_now: float
    best_later: float
    best_later_round: int | None
    play_now: bool = False  # the season plan puts it in this round (one chip a round)


@dataclass(frozen=True)
class Recommendation:
    plans: tuple[TransferPlan, ...]  # best first
    hit: HitVerdict | None
    chips: tuple[ChipOption, ...]
    budget_value: float

    @property
    def best(self) -> TransferPlan:
        return self.plans[0]


def recommend(
    outlook: Outlook,
    *,
    lineup: tuple[str, ...],
    bank: float,
    free_transfers: int,
    first_race: bool = False,
    horizon: int = 4,
    max_transfers: int = 4,
    rounds_left: int | None = None,
    price_weight: float = 1.0,
    chips_available: tuple[str, ...] = (),
    schedule: ChipSchedule | None = None,
    locked: tuple[str, ...] = (),
    banned: tuple[str, ...] = (),
    departed: int = 0,
    time_limit: float = 20.0,
) -> Recommendation:
    """Rank one plan per transfer count, each optimal over the horizon given that count.

    ``price_weight`` scales what budget growth counts for: 0 plays for points alone.
    """
    horizon = min(horizon, len(outlook.rounds))
    after = max(0, (rounds_left if rounds_left is not None else len(outlook.rounds)) - horizon)
    worth = bank + sum(outlook.price[0, outlook.indices(lineup)]) if lineup else bank
    lam = price_weight * budget_value(outlook, budget=float(worth), rounds_left=after)
    planned = _planned_chips(outlook, schedule, horizon)
    common = dict(
        lineup=tuple(lineup),
        bank=bank,
        free_transfers=free_transfers,
        first_race=first_race,
        budget_value=lam,
        locked=locked,
        banned=banned,
        departed=departed,
    )
    squad = outlook.rules.n_drivers + outlook.rules.n_constructors
    counts: list[int | None]
    if first_race:  # transfers are unlimited, so there is no trade-off per count to show
        counts = [0, None] if lineup else [None]
    else:
        counts = list(range(min(max_transfers, squad) + 1))
    playable = [c for c in chips_available if not (first_race and c in LOCKED_FIRST_RACE)]
    in_model = [c for c in playable if c not in (AUTOPILOT, FINAL_FIX)]
    solve = partial(solve_horizon, time_limit=time_limit, gap=GAP)
    moved = [c for c in in_model if c in planned]
    problems = [outlook.problem(0, horizon, **common, chip_fixed=planned, transfers_now=k) for k in counts]
    problems += [outlook.problem(0, horizon, **common, chip_fixed={**planned, c: 0}) for c in in_model]
    problems += [
        outlook.problem(0, horizon, **common, chip_fixed={k: t for k, t in planned.items() if k != c}) for c in moved
    ]
    solutions = iter(solve_all(partial(solve, p) for p in problems))
    runs = [next(solutions) for _ in counts]
    chip_runs = {c: next(solutions) for c in in_model}
    without = {c: next(solutions) for c in moved}
    # Some counts can be impossible, e.g. holding a team that breaks a lock or ban.
    solved: list[Plan] = [plan for plan in runs if plan is not None]
    if len(solved) == 2 and first_race and not solved[1].weeks[0].buys:
        solved.pop()  # free rein, and the best move is still to hold
    if not solved:
        raise Infeasible("No legal team meets the budget and the locks/bans you set")
    hold = solved[0]
    rows = [_describe(outlook, plan, hold, horizon) for plan in solved]
    ranked = tuple(sorted(rows, key=lambda r: (-round(r.value, 2), r.n_transfers)))  # ties: fewer moves
    return Recommendation(
        plans=ranked,
        hit=_hit_verdict(outlook, ranked),
        chips=_chip_options(outlook, ranked[0], playable, chip_runs, without, schedule),
        budget_value=lam,
    )


def _planned_chips(outlook: Outlook, schedule: ChipSchedule | None, horizon: int) -> dict[str, int]:
    """Chips the season plan puts later in this horizon shape what is worth buying today."""
    if schedule is None:
        return {}
    index = {r: t for t, r in enumerate(outlook.rounds[:horizon])}
    return {
        chip: index[r]
        for chip, r in schedule.assignment.items()
        if index.get(r, 0) > 0 and chip not in (AUTOPILOT, FINAL_FIX)
    }


def sampled_points(outlook: Outlook, plan: Plan) -> np.ndarray:
    """``(T, N)`` simulated team points for a plan, net of hits."""
    out = []
    for t, week in enumerate(plan.weeks):
        weekend = outlook.weekends[t]
        table = weekend.points_no_negative if week.chip == "no_negative" else weekend.points
        total = table[:, outlook.indices(week.scoring_lineup)].sum(1)
        total = total + table[:, outlook.assets.index(week.boost)]
        if week.triple:
            total = total + 2 * table[:, outlook.assets.index(week.triple)]
        out.append(total - week.hits * outlook.rules.transfer_penalty)
    return np.array(out)


def _describe(outlook: Outlook, plan: Plan, hold: Plan, horizon: int) -> TransferPlan:
    week, base = plan.weeks[0], hold.weeks[0]
    cost = week.hits * outlook.rules.transfer_penalty
    held = outlook.indices(week.lineup)
    gain = sampled_points(outlook, plan).sum(0) - sampled_points(outlook, hold).sum(0)
    return TransferPlan(
        n_transfers=len(week.buys),
        plan=plan,
        hit_cost=cost,
        xp_now=week.expected_points + cost,
        delta_xp_now=week.expected_points - base.expected_points,
        xp_horizon=plan.expected_points,
        delta_xp_horizon=plan.expected_points - hold.expected_points,
        value=plan.objective,
        delta_value=plan.objective - hold.objective,
        price_change_now=float((outlook.price[1, held] - outlook.price[0, held]).sum()),
        delta_budget=plan.terminal_budget - hold.terminal_budget,
        bank_after=week.bank,
        p_beats_hold=float((gain > 0).mean()),
    )


def _hit_verdict(outlook: Outlook, ranked) -> HitVerdict | None:
    free = next((p for p in ranked if p.hit_cost == 0), None)
    paid = next((p for p in ranked if p.hit_cost > 0), None)
    if free is None or paid is None:
        return None
    lead = sampled_points(outlook, paid.plan) - sampled_points(outlook, free.plan)
    running = lead.mean(1).cumsum()
    later_hits = sum(w.hits for w in paid.plan.weeks[1:]) - sum(w.hits for w in free.plan.weeks[1:])
    # "Paid back" means ahead and staying ahead, not a one-week blip.
    ahead = [t for t in range(len(running)) if (running[t:] > 0).all()]
    return HitVerdict(
        # An edge inside the solver's own tolerance is not a reason to spend points.
        justified=paid.value - free.value > GAP * abs(free.value),
        best_free=free,
        best_hit=paid,
        gross_gain=float(running[-1]) + paid.hit_cost + later_hits * outlook.rules.transfer_penalty,
        cost=paid.hit_cost,
        net_value=paid.value - free.value,
        breakeven_round=outlook.rounds[ahead[0]] if ahead else None,
        p_pays_off=float((lead.sum(0) > 0).mean()),
    )


def _chip_options(
    outlook: Outlook,
    best: TransferPlan,
    playable: list[str],
    solved: Mapping[str, Plan | None],
    without: Mapping[str, Plan | None],
    schedule: ChipSchedule | None,
) -> tuple[ChipOption, ...]:
    """Each chip played this round against the best plan without one, and against waiting.
    Chips the season plan has later in the horizon stay there on both sides, except the chip
    itself: ``without`` holds the best plan that never plays it."""
    options = []
    now = outlook.rounds[0]
    for chip in playable:
        plan: Plan | None
        if chip in (AUTOPILOT, FINAL_FIX):
            # These do not change which team is best, only what it scores on the day.
            plan = _with_day_chip(outlook, best.plan, chip)
        else:
            plan = solved[chip]
        if plan is None:
            continue  # the locks leave no legal way to play it
        later, when = 0.0, None
        if schedule is not None and chip in schedule.gain:
            tail = schedule.gain[chip][1:]
            if np.isfinite(tail).any():
                later = float(np.nanmax(tail))
                when = schedule.rounds[1 + int(np.nanargmax(tail))]
        base = without.get(chip)
        gain = plan.objective - (best.value if base is None else base.objective)
        play = schedule is not None and schedule.assignment.get(chip) == now
        options.append(ChipOption(chip, plan, gain, later, when, play))
    return tuple(sorted(options, key=lambda o: (not o.play_now, o.best_later - o.gain_now)))


def _with_day_chip(outlook: Outlook, plan: Plan, chip: str) -> Plan:
    week = plan.weeks[0]
    if chip == AUTOPILOT:
        gain = outlook.autopilot_gain(0, week.lineup, week.boost)
    else:
        gain = outlook.final_fix_gain(0, week.lineup, week.boost, week.bank)
    week = replace(week, chip=chip, expected_points=week.expected_points + gain)
    return replace(plan, weeks=(week, *plan.weeks[1:]), objective=plan.objective + gain)


def chip_label(chip: str | None) -> str:
    return CHIP_NAMES.get(chip, "None") if chip else "None"
