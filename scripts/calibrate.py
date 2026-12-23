"""Compare the simulator with the 2026 season, to check or retune ``SimParams``.

    python -m scripts.calibrate --sims 4000

The targets were measured on the 2026 results (OpenF1) and official scores. The simulated side
uses the synthetic field over the 2027 calendar, so look for the same general shape, not equality.
"""

from __future__ import annotations

import argparse

import numpy as np

from engine.rules import load_rules
from scripts.make_mock_data import tables
from simulator.field import Field, Race
from simulator.weekend import WeekendResult, simulate_weekend

#: measure -> (2026 value, how far off is still fine)
TARGETS = {
    "places between grid and finish, classified cars": (2.8, 0.4),
    "correlation of grid and finish, classified cars": (0.79, 0.08),
    "share of cars not classified": (0.18, 0.04),
    "overtakes scored per driver per Grand Prix": (5.5, 1.0),
}


def measure(weekends: list[WeekendResult]) -> dict[str, float]:
    moved, together, out, passes = [], [], [], []
    for w in weekends:
        ok = w.classified
        moved.append(np.abs(w.grid - w.finish)[ok].mean())
        together.append(
            np.mean(
                [np.corrcoef(g[k], f[k])[0, 1] for g, f, k in zip(w.grid[:300], w.finish[:300], ok[:300], strict=True)]
            )
        )
        out.append(1 - ok.mean())
        passes.append(w.categories["r_overtakes"][: ok.shape[1]].mean())
    return dict(zip(TARGETS, map(float, map(np.mean, (moved, together, out, passes))), strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--sims", type=int, default=4_000)
    args = parser.parse_args()
    drivers, constructors, calendar = tables()
    field = Field.from_frames(drivers, constructors)
    rules = load_rules()
    weekends = [simulate_weekend(field, Race.from_row(row), rules, n=args.sims) for _, row in calendar.iterrows()]
    for name, value in measure(weekends).items():
        target, slack = TARGETS[name]
        print(f"{name:<50} {value:6.2f}   2026: {target:5.2f}   {'ok' if abs(value - target) <= slack else 'OFF'}")
    spread = np.mean([w.points.std(0) for w in weekends], 0)[: len(field.drivers)]
    print(f"{'SD of a driver score, lowest to highest':<50} {spread.min():.0f}-{spread.max():.0f}   2026: 9-22")


if __name__ == "__main__":
    main()
