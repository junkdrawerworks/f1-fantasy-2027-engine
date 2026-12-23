"""The scoring engine. One implementation, used by the simulator and by the tests.

Every function is vectorised over leading dimensions: driver arrays are ``(..., D)``
and may just as well be a single race of shape ``(D,)``. Results are dictionaries of
*scoring categories*, because the No Negative chip floors each category separately,
not the weekend total. For a constructor the two drivers' values are combined before
the floor is applied (checked against the official 2026 feed).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from engine.rules import Rules

Categories = dict[str, np.ndarray]
#: Sorts behind every real position.
NOT_CLASSIFIED = 99


def _table(points: tuple[int, ...]) -> np.ndarray:
    """Lookup by 1-based position; 0 for everything outside the points."""
    table = np.zeros(NOT_CLASSIFIED + 1)
    table[1 : len(points) + 1] = points
    return table


def _false(like: np.ndarray) -> np.ndarray:
    return np.zeros(np.shape(like), dtype=bool)


# --------------------------------------------------------------------------- drivers


def score_qualifying(rules: Rules, position, no_time=None, dsq=None) -> Categories:
    """Driver points for qualifying. No time in Q1, absent or disqualified: -5 only."""
    position = np.asarray(position, dtype=int)
    no_time = _false(position) if no_time is None else np.asarray(no_time, bool)
    dsq = _false(position) if dsq is None else np.asarray(dsq, bool)
    out = no_time | dsq
    return {
        "q_position": np.where(out, 0.0, _table(rules.quali_points)[position]),
        "q_nc": np.where(out, float(rules.quali_nc), 0.0),
    }


def score_race(
    rules: Rules,
    grid,
    finish,
    classified,
    overtakes=0,
    fastest_lap=None,
    dotd=None,
    dsq=None,
    *,
    sprint: bool = False,
) -> Categories:
    """Driver points for a Grand Prix or a Sprint.

    * Positions gained or lost are against the official starting grid, not qualifying.
    * An unclassified driver takes the penalty instead of any positions lost, and has no
      finishing position, so gains nothing either. Overtakes and a fastest lap still count.
    * A disqualified driver scores nothing but the penalty.
    """
    grid = np.asarray(grid, dtype=int)
    finish = np.asarray(finish, dtype=int)
    classified = np.asarray(classified, bool)
    dsq = _false(classified) if dsq is None else np.asarray(dsq, bool)
    fastest_lap = _false(classified) if fastest_lap is None else np.asarray(fastest_lap, bool)
    dotd = _false(classified) if dotd is None else np.asarray(dotd, bool)
    overtakes = np.broadcast_to(np.asarray(overtakes, dtype=float), classified.shape)

    scored = classified & ~dsq
    result = _table(rules.sprint_points if sprint else rules.race_points)
    diff = (grid - finish).astype(float)
    if sprint:
        diff = np.maximum(diff, -float(rules.sprint_max_positions_lost))
    moved = np.where(diff > 0, diff * rules.position_gained, -diff * rules.position_lost)

    p = "s" if sprint else "r"
    lap_points = rules.sprint_fastest_lap if sprint else rules.race_fastest_lap
    cats = {
        f"{p}_result": np.where(scored, result[np.where(scored, finish, NOT_CLASSIFIED)], 0.0),
        f"{p}_positions": np.where(scored, moved, 0.0),
        f"{p}_overtakes": np.where(dsq, 0.0, overtakes * rules.overtake),
        f"{p}_fastest_lap": np.where(fastest_lap & ~dsq, float(lap_points), 0.0),
        f"{p}_nc": np.where(scored, 0.0, float(rules.sprint_nc if sprint else rules.race_nc)),
    }
    if not sprint:
        cats["r_dotd"] = np.where(dotd & ~dsq, float(rules.driver_of_the_day), 0.0)
    return cats


# ---------------------------------------------------------------------- constructors


def score_progression(rules: Rules, reached_q2, reached_q3) -> np.ndarray:
    """Constructor Q2/Q3 bonus. Inputs are ``(..., 2)``; only the best tier is paid."""
    n2 = np.asarray(reached_q2, bool).sum(-1)
    n3 = np.asarray(reached_q3, bool).sum(-1)
    return np.select(
        [n3 >= 2, n3 == 1, n2 >= 2, n2 == 1],
        [rules.con_both_q3, rules.con_one_q3, rules.con_both_q2, rules.con_one_q2],
        rules.con_neither_q2,
    ).astype(float)


def score_pit_stops(rules: Rules, fastest_stop) -> Categories:
    """Pit points from each constructor's fastest stop, ``(..., C)`` seconds.

    NaN means no stop was made. Times are judged to the hundredth, as published.
    """
    raw = np.asarray(fastest_stop, dtype=float)
    t = np.round(np.where(np.isnan(raw), np.inf, raw), 2)
    tiers = np.zeros(t.shape)
    for bound, points in reversed(rules.pit_tiers):
        tiers = np.where(t < bound, float(points), tiers)
    quickest = t.min(-1, keepdims=True)
    fastest = (t == quickest) & np.isfinite(t)
    return {
        "p_tier": tiers,
        "p_fastest": np.where(fastest, float(rules.pit_fastest_bonus), 0.0),
        "p_record": np.where(fastest & (t < rules.pit_world_record), float(rules.pit_record_bonus), 0.0),
    }


def score_constructors(
    rules: Rules,
    driver_cats: Mapping[str, np.ndarray],
    pairs: np.ndarray,
    *,
    reached_q2=None,
    reached_q3=None,
    fastest_stop=None,
    quali_dsq=None,
    sprint_dsq=None,
    race_dsq=None,
) -> Categories:
    """Constructor points. ``pairs`` is ``(C, 2)`` driver indices.

    Both drivers' points in every category except Driver of the Day, plus Q2/Q3
    progression, pit stops, and the extra penalty the team takes for a disqualification.
    """
    cats = {k: v[..., pairs].sum(-1) for k, v in driver_cats.items() if k != "r_dotd"}
    if reached_q2 is not None and reached_q3 is not None:
        cats["q_progression"] = score_progression(
            rules, np.asarray(reached_q2)[..., pairs], np.asarray(reached_q3)[..., pairs]
        )
    if fastest_stop is not None:
        cats.update(score_pit_stops(rules, fastest_stop))
    for name, flags, extra in (
        ("q_dsq", quali_dsq, rules.con_quali_dsq_extra),
        ("s_dsq", sprint_dsq, rules.con_sprint_dsq_extra),
        ("r_dsq", race_dsq, rules.con_race_dsq_extra),
    ):
        if flags is not None:
            cats[name] = np.asarray(flags, bool)[..., pairs].sum(-1) * float(extra)
    return cats


# -------------------------------------------------------------------------- totals


def total(cats: Mapping[str, np.ndarray], prefixes: Iterable[str] | None = None) -> np.ndarray:
    """Sum the categories (all, or those of the given sessions: ``"q"``, ``"s"``, ``"r"``, ``"p"``)."""
    keep = tuple(prefixes) if prefixes else None
    return np.sum([v for k, v in cats.items() if keep is None or k[0] in keep], axis=0)


def total_no_negative(cats: Mapping[str, np.ndarray]) -> np.ndarray:
    """Sum with every category floored at zero, as under the No Negative chip."""
    return np.sum([np.maximum(v, 0.0) for v in cats.values()], axis=0)


def score_team(
    rules: Rules,
    points: Mapping[str, float],
    lineup: Iterable[str],
    *,
    boost: str,
    triple: str | None = None,
    hits: int = 0,
    late_creation: bool = False,
) -> float:
    """Team points for one weekend.

    ``points`` are per-asset weekend points (already floored if No Negative is in play).
    Transfer penalties are taken whatever chip is active.
    """
    lineup = list(lineup)
    if boost not in lineup:
        raise ValueError(f"Boost driver {boost} is not in the team")
    if triple is not None:
        if triple not in lineup:
            raise ValueError(f"3x driver {triple} is not in the team")
        if triple == boost:
            raise ValueError("The 3x and 2x Boosts must go to different drivers")
    score = sum(points[a] for a in lineup) + points[boost]
    if triple is not None:
        score += 2 * points[triple]
    score -= hits * rules.transfer_penalty
    return score - (rules.late_creation_penalty if late_creation else 0)
