"""Weekly price changes: average points over the last three rounds, per $M of price."""

from __future__ import annotations

import numpy as np

from engine.rules import Rules


def price_step(rules: Rules, price, avg_points) -> np.ndarray:
    """The price change after a round, given the trailing average *including* that round."""
    price = np.asarray(price, dtype=float)
    ppm = np.asarray(avg_points, dtype=float) / price
    great, good, poor = rules.price_ppm_thresholds
    eps = 1e-9
    tier = np.select([ppm >= great - eps, ppm >= good - eps, ppm >= poor - eps], [0, 1, 2], 3)
    step = np.where(
        price >= rules.price_tier_boundary - eps,
        np.asarray(rules.price_steps_high)[tier],
        np.asarray(rules.price_steps_low)[tier],
    )
    new = np.clip(np.round(price + step, 1), rules.price_min, rules.price_max)
    return np.round(new - price, 1)


def points_needed(rules: Rules, price: float, recent: list[float]) -> dict[float, float]:
    """Points an asset must score next round for each price move, given its recent scores.
    Scores are whole numbers, so a requirement of 39.01 means 40."""
    price = round(float(price), 1)
    recent = list(recent)[-(rules.price_window - 1) :]
    n = len(recent) + 1
    steps = rules.price_steps_high if price >= rules.price_tier_boundary else rules.price_steps_low
    needed = {
        step: float(np.ceil(thr * price * n - sum(recent) - 1e-6))
        for step, thr in zip(steps, rules.price_ppm_thresholds, strict=False)
    }
    needed[steps[-1]] = float("-inf")
    return needed


def simulate_price_paths(rules: Rules, start_price, points: np.ndarray, history: np.ndarray) -> np.ndarray:
    """Price paths under simulated points.

    ``points`` is ``(T, N, A)``; ``history`` is ``(H, A)`` past scores, oldest first (NaN if
    the asset did not take part). Returns ``(T + 1, N, A)``: row ``t`` is the price that
    applies at the deadline before week ``t``.
    """
    n_weeks, n_sims, n_assets = points.shape
    out = np.empty((n_weeks + 1, n_sims, n_assets), dtype=np.float32)
    out[0] = np.asarray(start_price, dtype=float)
    keep = rules.price_window - 1
    past = [np.broadcast_to(h, (n_sims, n_assets)) for h in np.asarray(history)[-keep:]]
    for t in range(n_weeks):
        window = np.stack([*past, points[t]])[-rules.price_window :]
        counted = ~np.isnan(window)
        avg = np.where(counted, window, 0.0).sum(0) / np.maximum(counted.sum(0), 1)
        price = np.round(out[t].astype(float), 1)
        out[t + 1] = price + price_step(rules, price, avg)
        past = [*past, points[t]][-keep:]
    return out
