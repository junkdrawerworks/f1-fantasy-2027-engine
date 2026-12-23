"""Data in, recommendation out: the glue the CLI and the dashboard share."""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from data.dataset import Dataset
from engine.rules import Rules, load_rules
from engine.transfers import CHIPS
from optimizer.recommend import Recommendation, recommend
from optimizer.season import ChipSchedule, Outlook, schedule_chips
from simulator.field import Field, Overrides, Race
from simulator.pace import blend_testing, drift
from simulator.weekend import SimParams, WeekendResult, simulate_weekend
from state.team import TeamState

DEFAULT_SIMS = 10_000


@dataclass(frozen=True)
class Settings:
    n_sims: int = DEFAULT_SIMS
    seed: int = 2027
    horizon: int = 4
    max_transfers: int = 4
    risk_aversion: float = 0.0
    price_weight: float = 1.0


class Engine:
    def __init__(self, data: Dataset, rules: Rules | None = None, params: SimParams | None = None):
        self.data = data
        self.rules = rules or load_rules()
        self.params = params or SimParams()
        self.field = blend_testing(Field.from_frames(data.drivers, data.constructors), data.testing)
        self.races = [Race.from_row(row) for _, row in data.calendar.iterrows()]

    def rounds_from(self, round_: int) -> list[Race]:
        races = [r for r in self.races if r.round >= round_]
        if not races:
            raise ValueError(f"The season has no round {round_}")
        return races

    def simulate_round(
        self, round_: int, ahead: int = 0, *, overrides: Overrides | None = None, settings: Settings | None = None
    ) -> WeekendResult:
        """One round, seen from ``ahead`` rounds before it (further ahead is less certain)."""
        s = settings or Settings()
        return simulate_weekend(
            drift(self.field, ahead),
            self.rounds_from(round_)[0],
            self.rules,
            n=s.n_sims,
            seed=s.seed,
            overrides=overrides,
            params=self.params,
        )

    def simulate(
        self,
        round_: int,
        *,
        overrides: Overrides | None = None,
        settings: Settings | None = None,
        weeks: int | None = None,
    ) -> list[WeekendResult]:
        """Every remaining round (or the next ``weeks``). Overrides apply to the first only."""
        races = self.rounds_from(round_)[:weeks]

        def one(ahead: int) -> WeekendResult:
            return self.simulate_round(
                races[ahead].round,
                ahead,
                overrides=overrides if ahead == 0 else None,
                settings=settings,
            )

        # Each round has its own random stream, so the order they run in does not matter,
        # and numpy releases the GIL for nearly all of the work.
        with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            return list(pool.map(one, range(len(races))))

    def outlook(self, round_: int, weekends: list[WeekendResult], settings: Settings | None = None) -> Outlook:
        s = settings or Settings()
        prices = self.data.prices_for(round_)
        return Outlook.build(
            self.rules,
            weekends,
            np.array([prices[a] for a in self.data.assets]),
            self.data.points_history(round_, self.rules.price_window - 1),
            risk_aversion=s.risk_aversion,
        )

    def recommend(
        self,
        outlook: Outlook,
        team: TeamState,
        settings: Settings | None = None,
        *,
        schedule: ChipSchedule | None = None,
        locked: tuple[str, ...] = (),
        banned: tuple[str, ...] = (),
    ) -> Recommendation:
        s = settings or Settings()
        return recommend(
            outlook,
            lineup=team.lineup,
            bank=team.bank,
            free_transfers=team.free_transfers,
            first_race=team.first_race,
            horizon=s.horizon,
            max_transfers=s.max_transfers,
            rounds_left=len(self.rounds_from(team.round)),
            price_weight=s.price_weight,
            chips_available=team.chips_left(CHIPS),
            schedule=schedule,
            locked=locked,
            banned=banned,
        )

    def chip_schedule(
        self,
        outlook: Outlook,
        team: TeamState,
        *,
        window: int = 3,
        progress: Callable[[float], None] | None = None,
    ) -> ChipSchedule:
        return schedule_chips(
            outlook,
            lineup=team.lineup,
            bank=team.bank,
            free_transfers=team.free_transfers,
            first_race=team.first_race,
            available=tuple(c for c in CHIPS if c not in team.chips_used),
            window=window,
            progress=progress,
        )
