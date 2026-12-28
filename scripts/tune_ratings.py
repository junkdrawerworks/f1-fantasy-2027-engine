"""Choose ``RatingParams`` by how well each round is predicted from the rounds before it.

    python -m scripts.tune_ratings --seasons 2025 2026

Needs ``python -m data.history --season ...`` for each first. The defaults come from 2025 and
2026 together. The 2026 replay uses ``backtest.replay.PARAMS_2025`` instead, tuned on 2025
alone, so that it is not marked on its own homework.
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from data.history import HISTORY_DIR, load_history
from modeling.ratings import RatingParams, Ratings

TUNED = (
    "car_start", "driver_start", "car_drift", "driver_drift", "quali_noise",
    "race_noise", "car_race", "driver_race", "weekend_form",
)  # fmt: skip


def log_likelihood(results: pd.DataFrame, params: RatingParams) -> float:
    """One-round-ahead, starting from knowing nothing about who is quick."""
    params = params.for_season(results)
    teams = dict.fromkeys(sorted(results["team"].unique()), (0.0, params.car_start))
    ratings, total = Ratings.start(teams, params=params), 0.0
    for _, rows in results.rename(columns={"driver_id": "driver"}).groupby("round"):
        ratings, gained = ratings.ahead().update(rows)
        total += gained
    return total


def tune(seasons: list[pd.DataFrame], start: RatingParams | None = None) -> RatingParams:
    start = start or RatingParams()

    def build(x: np.ndarray) -> RatingParams:
        return replace(start, **dict(zip(TUNED, np.exp(x).tolist(), strict=True)))

    x0 = np.log([getattr(start, k) for k in TUNED])
    # A light pull towards the start keeps values the data cannot pin down from running off.
    fit = minimize(
        lambda x: -sum(log_likelihood(r, build(x)) for r in seasons) + 0.5 * (((x - x0) / 1.0) ** 2).sum(),
        x0,
        method="L-BFGS-B",
        options={"maxiter": 60},
    )
    return build(fit.x)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--seasons", type=int, nargs="+", default=[2025, 2026])
    args = parser.parse_args()
    seasons = [load_history(HISTORY_DIR / str(y)).results for y in args.seasons]
    before = RatingParams()
    after = tune(seasons, before)
    for year, results in zip(args.seasons, seasons, strict=True):
        print(f"{year} log-likelihood {log_likelihood(results, before):.1f} -> {log_likelihood(results, after):.1f}")
    for name in TUNED:
        print(f"    {name}: float = {getattr(after, name):.3g}")


if __name__ == "__main__":
    main()
