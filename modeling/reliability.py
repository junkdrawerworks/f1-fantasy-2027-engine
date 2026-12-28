"""Retirements and pit stops: small samples, pulled towards what we thought before.

A team starts maybe 40 races in half a season, so two extra failures say little. Each estimate
is the prior plus the evidence, weighted as if the prior were ``strength`` races (or stops)
already seen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from simulator.field import Field

DNF_STRENGTH = 25.0  # car-starts
STOP_STRENGTH = 12.0  # stops
FUMBLE_STRENGTH = 30.0
FUMBLE_S = 1.0  # this much over the crew's usual stop is a fumble
#: Quicker is a timing error; slower is a repair or a penalty served, not the crew's pace.
STOP_RANGE_S = (1.6, 15.0)


def update_retirements(field: Field, results: pd.DataFrame, *, strength: float = DNF_STRENGTH) -> Field:
    """Scale each car's chance of retiring towards the rate it has shown.

    Results do not say why a car stopped, so the evidence moves the mechanical and driver-error
    chances together, by team, keeping the split between them.
    """
    if results.empty:
        return field
    ran = results[results["started"].astype(bool)]
    out = ran["finish"].isna().groupby(ran["team"]).agg(["sum", "count"])
    mech, crash = field.mech_dnf.copy(), field.driver_dnf.copy()
    expected = 1 - (1 - mech[field.team_of]) * (1 - crash)
    for c, team in enumerate(field.constructors):
        if team not in out.index:
            continue
        pair = np.flatnonzero(field.team_of == c)
        prior = float(expected[pair].mean())
        seen, starts = out.loc[team, ["sum", "count"]].to_numpy(float)
        factor = (strength * prior + seen) / (strength + starts) / prior if prior > 0 else 1.0
        mech[c] = min(mech[c] * factor, 0.6)
        crash[pair] = np.minimum(crash[pair] * factor, 0.6)
    return field.replace(mech_dnf=mech, driver_dnf=crash)


def update_stops(field: Field, stops: pd.DataFrame) -> Field:
    """Each crew's usual stop, how much it varies, and how often one goes wrong."""
    lo, hi = STOP_RANGE_S
    good = stops[stops["stop_s"].between(lo, hi)]
    if good.empty:
        return field
    median, sigma, slow = field.pit_median.copy(), field.pit_sigma.copy(), field.pit_slow.copy()
    for c, team in enumerate(field.constructors):
        times = good.loc[good["team"] == team, "stop_s"].to_numpy(float)
        if not len(times):
            continue
        # Fumbles are measured from the crew's own usual stop, which they barely move.
        usual = float(np.median(times))
        clean = np.log(times[times <= usual + FUMBLE_S])
        n = len(clean)
        median[c] = np.exp((STOP_STRENGTH * np.log(median[c]) + clean.sum()) / (STOP_STRENGTH + n))
        spread = STOP_STRENGTH * sigma[c] ** 2 + ((clean - clean.mean()) ** 2).sum()
        sigma[c] = np.sqrt(spread / (STOP_STRENGTH + max(n - 1, 0)))
        slow[c] = (FUMBLE_STRENGTH * slow[c] + len(times) - n) / (FUMBLE_STRENGTH + len(times))
    return field.replace(pit_median=median, pit_sigma=sigma, pit_slow=slow)
