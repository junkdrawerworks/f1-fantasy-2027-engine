"""Does the advice hold up in seasons the engine was not built on? Several seasons, several seeds.

    python -m backtest.seasons --check     # can any forecast see the future? (minutes)
    python -m backtest.seasons             # every run (hours); stop and restart as you like
    python -m backtest.seasons --report    # the tables, from whatever has finished

Needs ``python -m backtest.past_seasons`` first, and ``python -m data.history --season 2026`` for
the season with official prices. Rating settings for a season are tuned on earlier seasons only;
2023 has none, so it uses 2024 and 2025. The simulator's constants all come from 2026.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.past_seasons import SIMULATED_DIR, price_season
from backtest.replay import STRATEGIES, look, replay
from data.history import HISTORY_DIR, History, load_history
from engine.cli import quiet_solver
from engine.pipeline import Settings
from engine.rules import Rules, load_rules
from modeling.ratings import RatingParams
from state.team import TeamState

RUNS_DIR = SIMULATED_DIR / "runs"
#: name -> (folder, seasons its rating settings may be tuned on)
SEASONS = {
    "2023": (SIMULATED_DIR / "2023", (2024, 2025)),
    "2024": (SIMULATED_DIR / "2024", (2023,)),
    "2025": (SIMULATED_DIR / "2025", (2023, 2024)),
    "2026 official prices": (HISTORY_DIR / "2026", (2023, 2024, 2025)),
}
ENGINE = "engine"
POLICIES = (ENGINE, "engine, one race ahead", "engine, points only", "last three scores", "pick once and hold")
SEEDS = tuple(range(1, 11))  # cheap drivers are often close to tied, so one run says little
ONE_PICK = {"pick once and hold"}  # a season is one decision, so its rounds give no range
SAME_EVERY_TIME = {"last three scores"}  # uses no simulation, so one seed says it all


@dataclass(frozen=True)
class Run:
    season: str
    policy: str
    seed: int

    @property
    def path(self) -> Path:
        return RUNS_DIR / f"{self.season}_{self.policy}_{self.seed}.csv".replace(" ", "-").replace(",", "")


@lru_cache(maxsize=8)
def load(season: str) -> tuple[History, Rules]:
    folder = SEASONS[season][0]
    path = folder / "rules.yaml"
    return load_history(folder), load_rules(path) if path.exists() else Rules()


def settings_for(season: str) -> RatingParams:
    """Tuned without the season itself, and kept in a file so that every run uses the same."""
    path = RUNS_DIR / "rating_settings.json"
    kept = json.loads(path.read_text()) if path.exists() else {}
    if season not in kept:
        from scripts.tune_ratings import tune

        others = [load_history(SIMULATED_DIR / str(y)).results for y in SEASONS[season][1]]
        kept[season] = {"tuned_on": SEASONS[season][1], **asdict(tune(others))}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(kept, indent=1))
    return RatingParams(**{k: v for k, v in kept[season].items() if k != "tuned_on"})


# ------------------------------------------------------------------- can it see the future?


def scramble(history: History, round_: int, rules: Rules, seed: int = 0) -> History:
    """The same season with everything that happened from ``round_`` on replaced by nonsense.
    What is public at that deadline stays: the calendar, who is entered, and that round's prices,
    which for simulated seasons are worked out again from the nonsense to prove they do not use it."""
    rng = np.random.default_rng(seed)
    results, stops, game = history.results.copy(), history.stops.copy(), history.game.copy()
    late = results["round"] >= round_
    for col in ("quali_position", "grid", "finish", "quali_gap_pct", "race_gap_pct"):
        results.loc[late, col] = rng.permutation(results.loc[late, col].to_numpy())
    results.loc[late, "started"] = rng.random(late.sum()) < 0.5
    stops.loc[stops["round"] >= round_, "stop_s"] = 9.0
    late = game["round"] >= round_
    for col in ("points", "points_no_negative", "race_points"):
        game.loc[late, col] = rng.normal(0, 60, late.sum()).round()
    if game["picked_pct"].isna().all():
        first = game[game["round"] == 1]
        opening = dict(zip(first["asset_id"], first["price"].astype(float), strict=True))
        game = price_season(game.drop(columns="price"), opening, rules)
    else:
        game.loc[late, ["picked_pct", "boosted_pct"]] = 50.0
        game.loc[game["round"] > round_, "price"] = 33.0
    return History(results, stops, game, history.rounds)


def advice(history: History, round_: int, rules: Rules, params: RatingParams, n_sims: int = 1_000) -> dict:
    """Everything the engine believes and recommends before ``round_``, for a new team."""
    view = look(history, round_, weeks=3, n_sims=n_sims, params=params, rules=rules)
    field, out = view.engine.field_at(round_), view.outlook
    team = TeamState(0, round_, (), 100.0, 2, first_race=True)
    week = view.engine.recommend(out, team, Settings(horizon=2)).best.plan.weeks[0]
    return {
        "price": out.price, "xp": out.xp, "rise": out.price_rise_prob, "scores": out.weekends[0].points,
        "quali": field.quali_pace, "race": field.race_pace, "sd": field.pace_sd,
        "retire": field.mech_dnf, "stops": field.pit_median,
        "team": np.array([*week.lineup, week.boost]),
    }  # fmt: skip


def rounds_to_check(history: History) -> list[int]:
    """The first, the sixth and the last, the first Sprint, and the first change of driver."""
    game, rounds = history.game, history.rounds
    seats = game.groupby(["asset_id", "team"])["round"].min()
    moved = seats[seats > 1]
    sprints = rounds.loc[rounds["is_sprint"].astype(bool), "round"]
    last = int(rounds["round"].max())
    picks = {1, min(6, last), last, *sprints.head(1).astype(int), *([int(moved.min())] if len(moved) else [])}
    return sorted(picks)


def leaks(season: str, round_: int) -> list[str]:
    """What changes in the advice when the future does. Must be nothing at all."""
    history, rules = load(season)
    params = settings_for(season)
    with quiet_solver():
        a = advice(history, round_, rules, params)
        b = advice(scramble(history, round_, rules), round_, rules, params)
    return [k for k in a if not np.array_equal(a[k], b[k])]


# --------------------------------------------------------------------------------- the runs


def play(run: Run, n_sims: int) -> Path:
    history, rules = load(run.season)
    with quiet_solver():
        table = replay(
            history, STRATEGIES[run.policy], n_sims=n_sims, params=settings_for(run.season), rules=rules, seed=run.seed
        )
    tmp = run.path.with_suffix(".tmp")
    table.assign(season=run.season, policy=run.policy, seed=run.seed).to_csv(tmp, index=False)
    tmp.replace(run.path)
    return run.path


def all_runs(seasons: list[str]) -> list[Run]:
    """Whole sets first: a season's first seed for every policy, then the next seed."""
    return [
        Run(season, policy, seed)
        for seed in SEEDS
        for season in seasons
        for policy in POLICIES
        if seed == SEEDS[0] or policy not in SAME_EVERY_TIME
    ]


def pool() -> ProcessPoolExecutor:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    return ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1), mp_context=get_context("spawn"))


# ------------------------------------------------------------------------------- the report


def read_runs(files: list[Path]) -> pd.DataFrame:
    return pd.concat([pd.read_csv(f, dtype={"season": str}) for f in files], ignore_index=True)


def lead_by_round(runs: pd.DataFrame, rival: str) -> pd.DataFrame:
    """The engine's points less ``rival``'s, round by round, averaged over seeds first."""
    mean = runs.groupby(["season", "round", "policy"])["points"].mean().unstack()
    return (mean[ENGINE] - mean[rival]).dropna().rename("lead").reset_index()


def interval(lead: pd.DataFrame, *, block: int = 4, draws: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% range for the mean lead. Resamples runs of ``block`` rounds within each season, since
    a good team stays good for a few rounds and neighbouring rounds are not independent."""
    rng = np.random.default_rng(seed)
    total, count = np.zeros(draws), 0
    for _, rows in lead.groupby("season"):
        x = rows.sort_values("round")["lead"].to_numpy(float)
        n, k = len(x), -(-len(x) // block)
        starts = rng.integers(0, n, (draws, k))
        picks = (starts[..., None] + np.arange(block)) % n
        total += x[picks.reshape(draws, -1)[:, :n]].sum(1)
        count += n
    lo, hi = np.quantile(total / count, [0.025, 0.975])
    return float(lo), float(hi)


def report(runs: pd.DataFrame) -> str:
    per = runs.groupby(["season", "policy"])["points"].mean().unstack().reindex(columns=list(POLICIES))
    seeds = runs.groupby(["season", "policy", "seed"])["points"].mean().groupby(["season", "policy"])
    spread = (seeds.max() - seeds.min()).unstack().reindex(columns=list(POLICIES))
    lines = ["Points a round", per.round(1).to_string(), "", "Best seed less worst", spread.round(1).to_string(), ""]
    simulated = runs[~runs["season"].str.contains("official")]
    for title, part in (("2023-2025", simulated), ("With 2026", runs)):
        lines.append(f"{title}: the engine's lead a round (95% range), share of rounds won, lead by season")
        for rival in POLICIES[1:]:
            lead = lead_by_round(part, rival)
            if lead.empty:
                continue
            lo, hi = interval(lead)
            span = "one pick a season" if rival in ONE_PICK else f"{lo:+.1f} to {hi:+.1f}"
            by = ", ".join(f"{str(k)[:4]} {v:+.1f}" for k, v in lead.groupby("season")["lead"].mean().items())
            won = (lead["lead"] > 0).mean()
            lines.append(f"  {rival:<24} {lead['lead'].mean():+6.1f} ({span})  {won:.0%}  {by}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only look for leaks")
    parser.add_argument("--report", action="store_true", help="only print the tables")
    parser.add_argument("--sims", type=int, default=2_000)
    args = parser.parse_args()
    if not args.report:
        seasons = [s for s, (folder, _) in SEASONS.items() if (folder / "game.csv").exists()]
        if not seasons:
            raise SystemExit("Nothing to replay yet. Run `python -m backtest.past_seasons` first")
        for season in seasons:
            settings_for(season)
        with pool() as workers:
            cases = [(s, r) for s in seasons for r in rounds_to_check(load(s)[0])]
            for (season, round_), found in zip(cases, workers.map(leaks, *zip(*cases, strict=True)), strict=True):
                print(
                    f"{season}, round {round_:>2}: {'LEAK in ' + ', '.join(found) if found else 'no leak'}", flush=True
                )
                if found:
                    raise SystemExit("A forecast changed when only the future did. Nothing was run.")
            if args.check:
                return
            todo = [r for r in all_runs(seasons) if not r.path.exists()]
            jobs = {workers.submit(play, r, args.sims): r for r in todo}
            for i, done in enumerate(as_completed(jobs), 1):
                error = done.exception()
                print(f"{i}/{len(todo)} {jobs[done].path.stem}{f' FAILED: {error!r}' if error else ''}", flush=True)
            if any(done.exception() for done in jobs):
                raise SystemExit("Some runs failed (see above), so there is no table: it would leave them out.")
    files = sorted(RUNS_DIR.glob("*.csv"))
    if not files:
        raise SystemExit("No finished runs yet")
    print(report(read_runs(files)))


if __name__ == "__main__":
    main()
