"""Prices and points from the official game's public JSON feed.

This is the undocumented feed behind fantasy.formula1.com, so treat it as a convenience:
if it moves, the CSV import (``prices.csv``) still works. A round's file holds the prices
that applied to that round and, once it has been run, each asset's points.
"""

from __future__ import annotations

import pandas as pd

from data.cache import ParquetCache
from data.feed_check import problems
from data.http import FetchError, JsonClient

BASE_URL = "https://fantasy.formula1.com/feeds"
#: The feed's three-letter constructor names -> ids used in this repo.
CONSTRUCTOR_IDS = {
    "Mercedes": "MER", "Ferrari": "FER", "McLaren": "MCL", "Red Bull Racing": "RBR",
    "Racing Bulls": "VRB", "Alpine": "ALP", "Audi": "AUD", "Haas F1 Team": "HAA",
    "Williams": "WIL", "Aston Martin": "AMR", "Cadillac": "CAD",
}  # fmt: skip


class OfficialFeed:
    def __init__(self, cache: ParquetCache | None = None, http: JsonClient | None = None):
        self.cache = cache or ParquetCache()
        self.http = http or JsonClient(BASE_URL, min_interval_s=0.5)

    def round(self, season: int, number: int, *, refresh: bool = False) -> pd.DataFrame:
        """round, asset_id, name, kind, price, previous_price, points, points_no_negative."""
        return self.cache.get(
            f"official/{season}/round_{number}",
            lambda: self.parse(self._download(season, number), number),
            max_age_s=6 * 3600,
            refresh=refresh,
        )

    def raw(self, season: int, number: int) -> dict:
        """The feed as it is served, unchecked and uncached."""
        # The feed address carries no season, so make sure it is serving the one asked for.
        schedule = self.http.get("v2/schedule/raceday_en.json")
        served = {str(f.get("Season")) for f in (schedule or {}).get("Data", {}).get("fixtures", [])}
        if str(season) not in served:
            raise FetchError(f"The official feed is serving {sorted(served)}, not {season}")
        payload = self.http.get(f"drivers/{number}_en.json")
        if not payload:
            raise FetchError(f"The official feed has no round {number}")
        return payload

    def _download(self, season: int, number: int) -> dict:
        payload = self.raw(season, number)
        wrong = problems(payload, CONSTRUCTOR_IDS)
        if wrong:
            raise FetchError(
                f"The official feed for round {number} has changed and was not used: {'; '.join(wrong)}. "
                "Import prices from a CSV instead."
            )
        return payload

    @staticmethod
    def parse(payload: dict, number: int) -> pd.DataFrame:
        rows = []
        for item in payload["Data"]["Value"]:
            if str(item["IsActive"]) != "1":
                continue  # leftovers of mid-season driver swaps
            is_driver = item["PositionName"] == "DRIVER"
            name = item["FUllName"]
            sessions = {
                s["sessiontype"]: (s["points"], s["nonegative_points"]) for s in item.get("SessionWisePoints") or []
            }
            rows.append(
                {
                    "round": number,
                    "asset_id": item["DriverTLA"] if is_driver else CONSTRUCTOR_IDS.get(name, name),
                    "name": name,
                    "kind": "driver" if is_driver else "constructor",
                    "team_name": item["TeamName"] or name,
                    "team": CONSTRUCTOR_IDS.get(item["TeamName"] or name, item["TeamName"] or name),
                    "price": float(item["Value"]),
                    "previous_price": float(item["OldPlayerValue"]),
                    "points": float(item["GamedayPoints"] or 0),
                    "points_no_negative": float(item["NoNegativePoints"] or 0),
                    "picked_pct": float(item.get("SelectedPercentage") or 0),
                    "boosted_pct": float(item.get("CaptainSelectedPercentage") or 0),
                    # The feed labels the Sprint itself "Sprint Qualifying".
                    "quali_points": _session(sessions, "Qualifying"),
                    "sprint_points": _session(sessions, "Sprint Qualifying"),
                    "race_points": _session(sessions, "Race"),
                }
            )
        return pd.DataFrame(rows)


def _session(sessions: dict, name: str) -> float:
    value = sessions.get(name, (None, None))[0]
    return float("nan") if value is None else float(value)
