"""Every number in the F1 Fantasy rulebook, in one place.

Values are the official 2026 rules (fantasy.formula1.com/en/game-rules and /faqs,
read December 2026). The 2027 rulebook had not been published then. When it is,
put the changed keys in ``config/rules_override.yaml``: no code change is needed.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path

import yaml

OVERRIDE_PATH = Path(__file__).resolve().parent.parent / "config" / "rules_override.yaml"


@dataclass(frozen=True)
class Rules:
    # --- squad -----------------------------------------------------------------
    n_drivers: int = 5
    n_constructors: int = 2
    cost_cap: float = 100.0

    # --- transfers ---------------------------------------------------------------
    free_transfers: int = 2
    max_carry: int = 1
    transfer_penalty: int = 10
    late_creation_penalty: int = 10
    #: The official text says Limitless carries nothing over. It is silent on the
    #: Wildcard, so assume the worse case.
    wildcard_carry: int = 0

    # --- qualifying ----------------------------------------------------------------
    q1_size: int = 22
    q2_size: int = 16
    q3_size: int = 10
    quali_points: tuple[int, ...] = (10, 9, 8, 7, 6, 5, 4, 3, 2, 1)
    quali_nc: int = -5
    con_neither_q2: int = -1
    con_one_q2: int = 1
    con_both_q2: int = 3
    con_one_q3: int = 5
    con_both_q3: int = 10
    con_quali_dsq_extra: int = -5

    # --- sprint --------------------------------------------------------------------
    sprint_points: tuple[int, ...] = (8, 7, 6, 5, 4, 3, 2, 1)
    sprint_nc: int = -10
    sprint_fastest_lap: int = 5
    sprint_max_positions_lost: int = 10
    con_sprint_dsq_extra: int = -10

    # --- race ----------------------------------------------------------------------
    race_points: tuple[int, ...] = (25, 18, 15, 12, 10, 8, 6, 4, 2, 1)
    race_nc: int = -20
    race_fastest_lap: int = 10
    driver_of_the_day: int = 10
    position_gained: int = 1
    position_lost: int = -1
    overtake: int = 1
    #: The rules table says "-20 per driver"; footnote **** says an extra 10, "resulting
    #: in -30 points as the driver's contribution". The worked total is used here.
    con_race_dsq_extra: int = -10

    # --- pit stops (Grand Prix only, on each constructor's fastest stop) ----------------
    #: (upper bound in seconds, exclusive; points)
    pit_tiers: tuple[tuple[float, int], ...] = ((2.0, 20), (2.2, 10), (2.5, 5), (3.0, 2))
    pit_fastest_bonus: int = 5
    pit_record_bonus: int = 15
    pit_world_record: float = 1.80

    # --- prices ----------------------------------------------------------------------
    #: Not published by F1. Recovered from the official 2026 price feed: it reproduces
    #: every active asset's move bar a handful (see README, "How the price model was checked").
    price_min: float = 3.0
    price_max: float = 34.0
    price_window: int = 3
    price_tier_boundary: float = 18.5
    price_ppm_thresholds: tuple[float, float, float] = (1.2, 0.9, 0.6)
    price_steps_high: tuple[float, float, float, float] = (0.3, 0.1, -0.1, -0.3)
    price_steps_low: tuple[float, float, float, float] = (0.6, 0.2, -0.2, -0.6)

    @property
    def max_free_transfers(self) -> int:
        return self.free_transfers + self.max_carry


def load_rules(path: Path | str | None = None) -> Rules:
    """Default rules plus any keys in the override file."""
    path = Path(path) if path else OVERRIDE_PATH
    if not path.exists():
        return Rules()
    raw = yaml.safe_load(path.read_text()) or {}
    known = {f.name for f in fields(Rules)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown rule key(s) in {path}: {', '.join(sorted(unknown))}")
    return replace(Rules(), **{k: _tuples(v) for k, v in raw.items()})


def _tuples(value):
    return tuple(_tuples(v) for v in value) if isinstance(value, list) else value
