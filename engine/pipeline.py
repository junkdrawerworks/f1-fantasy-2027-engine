"""Data in, recommendation out: the glue the CLI and the dashboard share."""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from data.dataset import Dataset
from engine.rules import Rules, load_rules
from engine.transfers import CHIPS
from modeling.fit import learn
from modeling.ratings import RatingParams
from optimizer.final_fix import FinalFix, rank_swaps, value_of_waiting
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
    def __init__(
        self,
        data: Dataset,
        rules: Rules | None = None,
        params: SimParams | None = None,
        *,
        ratings: RatingParams | None = None,
    ):
        self.data = data
        self.rules = rules or load_rules()
        self.params = params or SimParams()
        self.ratings = ratings
        self.field = blend_testing(Field.from_frames(data.drivers, data.constructors), data.testing)
        self.races = [Race.from_row(row) for _, row in data.calendar.iterrows()]
        self._learned: dict[int, Field] = {}

    def field_at(self, round_: int) -> Field:
        """The cars as they looked before ``round_``: your numbers, moved by every result since
        round 1 and by nothing later."""
        if round_ not in self._learned:
            results, stops = self.data.results, self.data.stops
            self._learned[round_] = learn(
                self.field,
                results[results["round"] < round_],
                stops[stops["round"] < round_],
                {r.round: r for r in self.races},
                params=self.ratings,
            )
        return self._learned[round_]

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
        race = self.rounds_from(round_)[0]
        now = self.races[max(0, self.races.index(race) - ahead)].round
        return simulate_weekend(
            drift(self.field_at(now), ahead),
            race,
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
        self.field_at(races[0].round)  # once, before the threads want it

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

    def prices(self, team: TeamState) -> dict[str, float]:
        """Today's prices, including what anyone in your team who has lost their seat sells for."""
        table = self.data.prices_for(team.round)
        return table | {a: self.data.last_price(a, team.round) for a in team.lineup if a not in table}

    def _holdings(self, team: TeamState) -> dict:
        """The team as the optimizer sees it. Someone off the grid has to be replaced, so they
        are already cash; the replacement still counts as a transfer."""
        prices, known = self.prices(team), set(self.data.assets)
        gone = [a for a in team.lineup if a not in known]
        return dict(
            lineup=tuple(a for a in team.lineup if a in known),
            bank=round(team.bank + sum(prices[a] for a in gone), 1),
            free_transfers=team.free_transfers,
            first_race=team.first_race,
            departed=len(gone),
        )

    def final_fix(
        self,
        team: TeamState,
        boost: str,
        overrides: Overrides,
        settings: Settings | None = None,
    ) -> FinalFix:
        """Whether to play Final Fix now, for the line-up you locked in this weekend.
        ``overrides.known_grid`` is the real grid; qualifying gaps sharpen the race forecast."""
        if not overrides.known_grid:
            raise ValueError("Final Fix is decided on the real grid: give overrides.known_grid")
        s = settings or Settings()
        now = self.simulate_round(team.round, overrides=overrides, settings=s)
        prices = self.data.prices_for(team.round)
        price = np.array([prices[a] for a in self.data.assets])
        swaps = rank_swaps(now, price, lineup=team.lineup, boost=boost, bank=team.bank)
        later = [r for r in self.races if r.round > team.round]
        waiting = 0.0
        if later:
            rest = self.simulate(later[0].round, settings=replace(s, n_sims=min(s.n_sims, 10_000)))
            outlook = self.outlook(team.round, rest, s)
            drivers = [a for a in team.lineup if a in self.data.drivers["driver_id"].to_numpy()]
            draws = []
            for t in range(len(rest)):
                best = max(drivers, key=lambda d: outlook.xp[t, outlook.assets.index(d)])
                draws.append(outlook.final_fix_draws(t, team.lineup, best, team.bank))
            waiting = value_of_waiting(draws)
        return FinalFix(tuple(swaps), waiting)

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
            **self._holdings(team),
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
            **self._holdings(team),
            available=tuple(c for c in CHIPS if c not in team.chips_used),
            window=window,
            progress=progress,
        )
