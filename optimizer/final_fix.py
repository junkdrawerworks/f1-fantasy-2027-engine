"""Final Fix, decided when it is played: after qualifying, with the real grid.

The rules (2026): one driver may be swapped between qualifying and the Grand Prix, for that
race only. The driver who arrives scores race points only; the one who leaves keeps what they
have already scored. The 2x Boost cannot be moved, but it passes to the arrival if the driver
swapped out was wearing it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from simulator.weekend import WeekendResult


@dataclass(frozen=True)
class Swap:
    out: str
    into: str
    gain: float  # expected race points, doubled if the Boost is on the driver leaving
    p_better: float  # chance the swap scores more on the day
    out_points: float
    into_points: float
    bank_after: float


def rank_swaps(
    weekend: WeekendResult, price: np.ndarray, *, lineup: Sequence[str], boost: str, bank: float
) -> list[Swap]:
    """Every affordable driver swap, best first. ``weekend`` should be simulated from the real grid."""
    n_d = weekend.grid.shape[1]
    names, points = weekend.assets, weekend.race_points
    mean = points.mean(0)
    held = [names.index(a) for a in lineup]
    swaps = []
    for i in (i for i in held if i < n_d):
        times = 2 if names[i] == boost else 1
        for j in range(n_d):
            left = price[i] + bank - price[j]
            if j in held or left < -1e-9:
                continue
            swaps.append(
                Swap(
                    out=names[i],
                    into=names[j],
                    gain=float(times * (mean[j] - mean[i])),
                    p_better=float((points[:, j] > points[:, i]).mean()),
                    out_points=float(mean[i]),
                    into_points=float(mean[j]),
                    bank_after=round(float(left), 1),
                )
            )
    return sorted(swaps, key=lambda s: -s.gain)


def value_of_waiting(draws: Sequence[np.ndarray]) -> float:
    """What the chip is worth unplayed, over the rounds to come.

    ``draws[t]`` holds what the best swap would gain in simulated versions of round ``t``. You
    see each grid before you decide, so in every round you take the better of playing and
    waiting. That is worth more than the best single round's average.
    """
    value = 0.0
    for gains in reversed(draws):
        value = float(np.maximum(gains, value).mean())
    return value


@dataclass(frozen=True)
class FinalFix:
    swaps: tuple[Swap, ...]  # best first
    waiting: float  # expected gain from keeping the chip for a later round

    @property
    def play(self) -> bool:
        return bool(self.swaps) and self.swaps[0].gain > max(self.waiting, 0.0)

    @property
    def text(self) -> str:
        if not self.swaps:
            return "There is no driver you can afford to swap in."
        best = self.swaps[0]
        if best.gain <= 0:
            return "Keep it: no swap is expected to gain points."
        verb = "Play it" if self.play else "Keep it"
        return (
            f"{verb}: {best.out} to {best.into} is worth {best.gain:+.1f} points today, against "
            f"{self.waiting:.1f} on average for the best chance still to come."
        )
