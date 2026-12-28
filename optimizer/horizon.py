"""The multi-week transfer model.

One binary per asset per week says who is held. Buys and sells link the weeks, the bank is
carried as cash, and the free-transfer allowance (two, plus at most one carried) is state.
Prices follow the expected path from the simulator, so buying before a rise is worth real
budget later; money left at the end of the horizon is valued at ``budget_value`` points
per $M. Chips are binaries: Wildcard lifts the transfer count, Limitless swaps in a
separate one-week team, 3x Boost and No Negative change what a week scores.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from engine.rules import Rules
from engine.transfers import (
    AUTOPILOT,
    CHIPS,
    FINAL_FIX,
    LIMITLESS,
    LOCKED_FIRST_RACE,
    NO_NEGATIVE,
    TRIPLE,
    WILDCARD,
)
from optimizer.milp import Model


@dataclass(frozen=True)
class HorizonProblem:
    rules: Rules
    assets: tuple[str, ...]
    n_drivers_pool: int  # the first this-many assets are drivers
    rounds: tuple[int, ...]
    xp: np.ndarray  # (T, A) expected points
    xp_no_negative: np.ndarray  # (T, A)
    price: np.ndarray  # (T + 1, A) expected price at each deadline; row 0 is today's
    lineup: tuple[str, ...]  # empty before the first race
    bank: float  # with an empty line-up, the whole cost cap
    free_transfers: int
    departed: int = 0  # drivers you held who are no longer on sale; already counted in ``bank``
    first_race: bool = False  # unlimited transfers in week 0
    discount: float = 0.97  # per week, for uncertainty further out
    budget_value: float = 0.0  # points per $M of team value at the end of the horizon
    carry_value: float = 1.0  # points for ending the horizon with a transfer in hand
    #: chip -> weeks (0-based) it may be used in; chips not listed are off
    chip_weeks: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    chip_fixed: Mapping[str, int] = field(default_factory=dict)  # chip -> week it must be used in
    #: chips whose gain is worked out outside the model: chip -> (T,) points
    chip_constant: Mapping[str, np.ndarray] = field(default_factory=dict)
    #: points a chip must beat to be used inside this horizon (its value if kept for later)
    chip_reserve: Mapping[str, float] = field(default_factory=dict)
    transfers_now: int | None = None  # force exactly this many in week 0
    max_transfers_now: int | None = None
    locked: tuple[str, ...] = ()  # must be held in week 0
    banned: tuple[str, ...] = ()  # must not be held in week 0


@dataclass(frozen=True)
class WeekPlan:
    round: int
    lineup: tuple[str, ...]  # held after transfers
    scoring_lineup: tuple[str, ...]  # differs only under Limitless
    buys: tuple[str, ...]
    sells: tuple[str, ...]
    boost: str
    triple: str | None
    chip: str | None
    free_transfers: int
    hits: int
    bank: float
    team_value: float  # at this week's prices
    expected_points: float  # after the hit penalty, undiscounted


@dataclass(frozen=True)
class Plan:
    weeks: tuple[WeekPlan, ...]
    objective: float  # discounted points + value of budget growth and of a carried transfer
    terminal_budget: float  # expected team value + bank after the last week

    @property
    def expected_points(self) -> float:
        return sum(w.expected_points for w in self.weeks)


def solve_horizon(p: HorizonProblem, *, time_limit: float = 30.0, gap: float = 1e-4) -> Plan:
    rules, n_weeks, n_a, n_d = p.rules, len(p.rounds), len(p.assets), p.n_drivers_pool
    _validate(p)
    index = {a: i for i, a in enumerate(p.assets)}
    start = np.zeros(n_a)
    start[[index[a] for a in p.lineup]] = 1
    squad = rules.n_drivers + rules.n_constructors
    w = p.discount ** np.arange(n_weeks)
    dr, con = slice(0, n_d), slice(n_d, n_a)

    chips = _allowed_chips(p)
    m = Model()
    x = m.var((n_weeks, n_a))
    # Implied by x (see the facets below), so the solver need not branch on them.
    buy = m.var((n_weeks, n_a), integer=False)
    sell = m.var((n_weeks, n_a), integer=False)
    bank = m.var(n_weeks, hi=np.inf, integer=False)
    # Whole at any optimum: it costs points, and the transfer count it is bounded by is whole.
    hit = m.var(n_weeks, hi=squad, integer=False, gain=-rules.transfer_penalty * w)
    carry = m.var(n_weeks, hi=rules.max_carry)
    m.gain(carry[-1], p.carry_value * w[-1])
    boost = m.var((n_weeks, n_d), gain=p.xp[:, dr] * w[:, None])
    use = {
        chip: m.var(
            n_weeks,
            hi=[float(t in weeks) for t in range(n_weeks)],
            gain=np.asarray(p.chip_constant.get(chip, 0.0)) * w - p.chip_reserve.get(chip, 0.0),
        )
        for chip, weeks in chips.items()
    }

    lim = use.get(LIMITLESS)
    if lim is None:
        y = x
        m.gain(x, p.xp * w[:, None])
    else:
        y = m.var((n_weeks, n_a), gain=p.xp * w[:, None])

    for t in range(n_weeks):
        for team in (x, y) if lim is not None else (x,):
            m.add([(1, team[t, dr])], rules.n_drivers, rules.n_drivers)
            m.add([(1, team[t, con])], rules.n_constructors, rules.n_constructors)
        if lim is not None:
            m.add_each([(1, y[t]), (-1, x[t]), (-1, lim[t])], hi=0)
            m.add_each([(1, x[t]), (-1, y[t]), (-1, lim[t])], hi=0)
            m.add([(1, buy[t]), (squad, lim[t])], hi=squad)  # the held team does not move

        # Who is held, and what it costs.
        if t == 0:
            m.add_each([(1, x[0]), (-1, buy[0]), (1, sell[0])], start, start)
            m.add([(1, bank[0]), (p.price[0], buy[0]), (-p.price[0], sell[0])], p.bank, p.bank)
        else:
            m.add_each([(1, x[t]), (-1, x[t - 1]), (-1, buy[t]), (1, sell[t])], 0, 0)
            m.add([(1, bank[t]), (-1, bank[t - 1]), (p.price[t], buy[t]), (-p.price[t], sell[t])], 0, 0)
        m.add_each([(1, buy[t]), (-1, x[t])], hi=0)
        m.add_each([(1, sell[t]), (1, x[t])], hi=1)
        if t == 0:
            m.add_each([(1, buy[0])], hi=1 - start)
            m.add_each([(1, sell[0])], hi=start)
        else:
            m.add_each([(1, buy[t]), (1, x[t - 1])], hi=1)
            m.add_each([(1, sell[t]), (-1, x[t - 1])], hi=0)

        # Hits and the carried transfer. ``allowance`` = 2 + carry[t-1].
        free_run = [(squad, use[WILDCARD][t])] if WILDCARD in use else []
        minus = [(-c, v) for c, v in free_run]
        if t == 0 and p.first_race:
            m.add([(1, hit[0])], hi=0)
            m.add([(1, carry[0])], hi=0)
        else:
            prev = [] if t == 0 else [(1, carry[t - 1])]
            base = p.free_transfers if t == 0 else rules.free_transfers
            neg_prev = [(-c, v) for c, v in prev]
            m.add([(1, hit[t]), (-1, buy[t]), *prev, *free_run], lo=-base)
            m.add([(1, carry[t]), (1, buy[t]), (-1, hit[t]), *neg_prev, *minus], hi=base)
            m.add([(1, hit[t]), (squad, carry[t])], hi=squad)  # a hit cannot buy a carry
        if WILDCARD in use:
            m.add([(1, carry[t]), (rules.max_carry - rules.wildcard_carry, use[WILDCARD][t])], hi=rules.max_carry)
        if lim is not None:
            m.add([(1, carry[t]), (rules.max_carry, lim[t])], hi=rules.max_carry)

        m.add([(1, boost[t])], 1, 1)
        m.add_each([(1, boost[t]), (-1, y[t, dr])], hi=0)
        if use:
            m.add([(1, v[t]) for v in use.values()], hi=1)

    three = None
    if TRIPLE in use:
        three = m.var((n_weeks, n_d), gain=2 * p.xp[:, dr] * w[:, None])
        for t in range(n_weeks):
            m.add([(1, three[t]), (-1, use[TRIPLE][t])], 0, 0)
            m.add_each([(1, three[t]), (1, boost[t]), (-1, y[t, dr])], hi=0)
    if NO_NEGATIVE in use:
        lift = p.xp_no_negative - p.xp
        saved = m.var((n_weeks, n_a), gain=lift * w[:, None], integer=False)
        saved2 = m.var((n_weeks, n_d), gain=lift[:, dr] * w[:, None], integer=False)
        for t in range(n_weeks):
            m.add_each([(1, saved[t]), (-1, y[t])], hi=0)
            m.add([(1, saved[t]), (-squad, use[NO_NEGATIVE][t])], hi=0)
            m.add_each([(1, saved2[t]), (-1, boost[t])], hi=0)
            m.add([(1, saved2[t]), (-1, use[NO_NEGATIVE][t])], hi=0)
    for chip, var in use.items():
        week = p.chip_fixed.get(chip)
        m.add([(1, var)], *((1, 1) if week is not None else (0, 1)))
        if week is not None:
            m.add([(1, var[week])], 1, 1)

    if p.transfers_now is not None:
        m.add([(1, buy[0])], p.transfers_now, p.transfers_now)
    if p.max_transfers_now is not None:
        m.add([(1, buy[0])], hi=p.max_transfers_now)
    for asset in p.locked:
        m.add([(1, x[0, index[asset]])], 1, 1)
    for asset in p.banned:
        m.add([(1, x[0, index[asset]])], 0, 0)

    # Terminal budget is valued relative to today's, through a constant term, so that the
    # solver's relative gap refers to points and not to a large fixed sum.
    end = p.budget_value * w[-1]
    worth = p.bank + float((p.price[0] * start).sum())
    m.var(1, lo=1.0, hi=1.0, integer=False, gain=-end * worth)
    m.gain(x[-1], p.price[-1] * end)
    m.gain(bank[-1], end)

    values, objective = m.solve(time_limit=time_limit, gap=gap)
    return _read(p, values, objective, x, y, bank, hit, carry, boost, use, three)


# ------------------------------------------------------------------------- internals


def _allowed_chips(p: HorizonProblem) -> dict[str, tuple[int, ...]]:
    out = {}
    for chip in CHIPS:
        weeks = p.chip_weeks.get(chip, ())
        if chip in p.chip_fixed:
            weeks = (p.chip_fixed[chip],)
        if p.first_race and chip in LOCKED_FIRST_RACE:
            weeks = tuple(t for t in weeks if t > 0)
        if chip in (AUTOPILOT, FINAL_FIX) and chip not in p.chip_constant:
            weeks = ()
        if weeks:
            out[chip] = tuple(weeks)
    return out


def _validate(p: HorizonProblem) -> None:
    n_weeks, n_a = len(p.rounds), len(p.assets)
    for name, shape in (("xp", (n_weeks, n_a)), ("xp_no_negative", (n_weeks, n_a)), ("price", (n_weeks + 1, n_a))):
        got = getattr(p, name).shape
        if got != shape:
            raise ValueError(f"{name} has shape {got}, expected {shape}")
    if p.bank < -1e-6:
        raise ValueError(f"The bank is negative ({p.bank:.1f}): that team costs more than its budget")
    unknown = set(p.lineup) | set(p.locked) | set(p.banned)
    unknown -= set(p.assets)
    if unknown:
        raise ValueError(f"Not in the asset list: {', '.join(sorted(unknown))}")
    if p.lineup:
        drivers = sum(p.assets.index(a) < p.n_drivers_pool for a in p.lineup)
        if (drivers + p.departed, len(p.lineup) - drivers) != (p.rules.n_drivers, p.rules.n_constructors):
            raise ValueError(
                f"A team is {p.rules.n_drivers} drivers and {p.rules.n_constructors} constructors, "
                f"got {drivers} and {len(p.lineup) - drivers}"
            )
    elif not p.first_race:
        raise ValueError("An empty line-up is only allowed before the first race")


def _read(p, v, objective, x, y, bank, hit, carry, boost, use, three) -> Plan:
    rules, names = p.rules, np.array(p.assets)
    held_before = set(p.lineup)
    weeks, free = [], p.free_transfers
    for t, rnd in enumerate(p.rounds):
        held = v[x[t]] > 0.5
        scoring = v[y[t]] > 0.5
        lineup = tuple(names[held].tolist())
        b = int(np.argmax(v[boost[t]]))
        chip = next((c for c, var in use.items() if v[var[t]] > 0.5), None)
        tri = int(np.argmax(v[three[t]])) if chip == TRIPLE else None
        n_hits = int(round(v[hit[t]]))
        table = p.xp_no_negative if chip == NO_NEGATIVE else p.xp
        points = table[t, scoring].sum() + table[t, b] - rules.transfer_penalty * n_hits
        if tri is not None:
            points += 2 * p.xp[t, tri]
        if chip in p.chip_constant:
            points += float(p.chip_constant[chip][t])
        now = set(lineup)
        weeks.append(
            WeekPlan(
                round=int(rnd),
                lineup=lineup,
                scoring_lineup=tuple(names[scoring].tolist()),
                buys=tuple(a for a in lineup if a not in held_before),
                sells=tuple(sorted(held_before - now, key=p.assets.index)),
                boost=str(names[b]),
                triple=None if tri is None else str(names[tri]),
                chip=chip,
                free_transfers=free,
                hits=n_hits,
                bank=round(float(v[bank[t]]), 3),
                team_value=round(float(p.price[t, held].sum()), 3),
                expected_points=float(points),
            )
        )
        held_before = now
        free = rules.free_transfers + int(round(v[carry[t]]))
    last = v[x[-1]] > 0.5
    terminal = float(p.price[-1, last].sum() + v[bank[-1]])
    return Plan(tuple(weeks), objective, terminal)
