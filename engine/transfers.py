"""Transfer maths, shared by the optimizer and the saved team state."""

from __future__ import annotations

from collections.abc import Iterable

from engine.rules import Rules

WILDCARD = "wildcard"
LIMITLESS = "limitless"
TRIPLE = "triple_boost"
NO_NEGATIVE = "no_negative"
AUTOPILOT = "autopilot"
FINAL_FIX = "final_fix"

CHIPS: tuple[str, ...] = (WILDCARD, LIMITLESS, TRIPLE, NO_NEGATIVE, AUTOPILOT, FINAL_FIX)
#: Unavailable until the team has completed one full weekend.
LOCKED_FIRST_RACE = frozenset({WILDCARD, LIMITLESS, FINAL_FIX})
CHIP_NAMES = {
    WILDCARD: "Wildcard",
    LIMITLESS: "Limitless",
    TRIPLE: "3x Boost",
    NO_NEGATIVE: "No Negative",
    AUTOPILOT: "Autopilot",
    FINAL_FIX: "Final Fix",
}


def net_transfers(previous: Iterable[str], new: Iterable[str]) -> int:
    """Only the net difference to the previous race line-up counts, so reverted moves are free."""
    return len(set(new) - set(previous))


def hits(n_transfers: int, free: int, chip: str | None = None, *, first_race: bool = False) -> int:
    """Transfers beyond the allowance."""
    if first_race or chip in (WILDCARD, LIMITLESS):
        return 0
    return max(0, n_transfers - free)


def next_free_transfers(
    rules: Rules, n_transfers: int, free: int, chip: str | None = None, *, first_race: bool = False
) -> int:
    """The allowance for the next race: two, plus at most one unused.

    A carried transfer expires if unused, but then a fresh one carries in its place, so
    holding with three leaves three. Limitless never carries; nor does the first race,
    where transfers are unlimited rather than allotted.
    """
    if first_race or chip == LIMITLESS:
        return rules.free_transfers
    if chip == WILDCARD:
        return rules.free_transfers + min(rules.wildcard_carry, rules.max_carry)
    return rules.free_transfers + min(rules.max_carry, max(0, free - n_transfers))


def chip_available(chip: str, used: Iterable[str], *, first_race: bool) -> bool:
    return chip in CHIPS and chip not in set(used) and not (first_race and chip in LOCKED_FIRST_RACE)
