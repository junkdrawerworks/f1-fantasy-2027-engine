"""Check the scoring engine against the official game, race by race.

    python -m scripts.backtest_scoring --season 2026 --rounds 1-5

Rebuilds each round's qualifying, Sprint and race points from OpenF1 results and compares
them with the official feed. Overtakes, fastest lap and Driver of the Day are validated by
F1 and not published per race, so for the race the check is that what is left over once
positions, places gained and penalties are taken off is a whole number that is not negative.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.official_feed import OfficialFeed
from data.openf1_client import OpenF1Client
from engine.rules import load_rules
from engine.scoring import score_progression, score_qualifying, score_race, total


@dataclass
class Check:
    round: int
    session: str
    compared: int
    mismatches: list[str]


def check_round(number: int, keys: dict[str, int], official: pd.DataFrame, api: OpenF1Client) -> list[Check]:
    rules = load_rules()
    feed = official.set_index("asset_id")
    team = feed["team_name"]
    out = []

    quali = api.results(keys["Qualifying"]).dropna(subset=["driver_id"]).set_index("driver_id")
    quali = quali[quali.index.isin(feed.index)]
    no_time = quali["position"].isna()
    place = quali["position"].fillna(99).astype(int)
    mine = pd.Series(total(score_qualifying(rules, place, no_time, quali["dsq"].fillna(False))), index=quali.index)
    bad = [
        f"{d}: {mine[d]:.0f} vs official {feed.quali_points[d]:.0f}"
        for d in mine.index
        if mine[d] != feed.quali_points[d]
    ]
    out.append(Check(number, "qualifying", len(mine), bad))

    bad, count = [], 0
    for con, row in feed[feed.kind == "constructor"].iterrows():
        pair = [d for d in quali.index if team[d] == row["name"]]
        if len(pair) != 2:
            continue
        count += 1
        q = place[pair].to_numpy()
        bonus = float(score_progression(rules, q <= rules.q2_size, q <= rules.q3_size))
        bonus += rules.con_quali_dsq_extra * int(quali["dsq"].fillna(False)[pair].sum())
        want = row.quali_points - sum(feed.quali_points[d] for d in pair)
        if bonus != want:
            bad.append(f"{con}: bonus {bonus:.0f} vs official {want:.0f}")
    out.append(Check(number, "Q2/Q3 bonus", count, bad))

    for name, grid_from, col, sprint in (
        ("Race", "Qualifying", "race_points", False),
        ("Sprint", "Sprint Qualifying", "sprint_points", True),
    ):
        if name not in keys or grid_from not in keys:
            continue
        res = api.results(keys[name]).dropna(subset=["driver_id"]).set_index("driver_id")
        res = res[res.index.isin(feed.index)]
        grid = api.starting_grid(keys[grid_from]).set_index("driver_id")["position"]
        grid = grid.reindex(res.index)
        ok = grid.notna()
        res, grid = res[ok], grid[ok]
        out_of_it = res["position"].isna() | res[["dns", "dsq"]].fillna(False).any(axis=1)
        finish = res["position"].fillna(99).astype(int)
        base = total(
            score_race(rules, grid.astype(int), finish, ~out_of_it, dsq=res["dsq"].fillna(False), sprint=sprint)
        )
        left = feed.loc[res.index, col].to_numpy() - base
        bad = [
            f"{d}: base {b:.0f}, official {feed.loc[d, col]:.0f}"
            for d, b, r in zip(res.index, base, left, strict=True)
            if r < 0 or r != np.round(r)
        ]
        out.append(Check(number, name.lower(), len(res), bad))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--rounds", default="1-3", help="e.g. 1-5")
    args = parser.parse_args()
    first, _, last = args.rounds.partition("-")
    api, feed = OpenF1Client(), OfficialFeed()
    sessions = api.sessions(args.season)
    sessions = sessions[~sessions["is_cancelled"].fillna(False).astype(bool)]
    races = sessions[sessions["session_name"] == "Race"].sort_values("date_start")
    # Races called off late are still listed; they have no results.
    held = list(races["meeting_key"])
    number = 0
    for meeting in held:
        rows = sessions[sessions["meeting_key"] == meeting]
        keys = dict(zip(rows["session_name"], rows["session_key"].astype(int), strict=True))
        if number + 1 > int(last or first):
            break
        if api.results(keys["Race"]).empty:
            continue
        number += 1
        if number < int(first):
            continue
        for check in check_round(number, keys, feed.round(args.season, number), api):
            good = check.compared - len(check.mismatches)
            print(
                f"round {check.round:>2} {check.session:<12} {good}/{check.compared} agree",
                *check.mismatches,
                sep="\n    ",
            )


if __name__ == "__main__":
    main()
