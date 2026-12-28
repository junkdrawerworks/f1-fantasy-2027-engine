"""OpenF1 (https://openf1.org): laps, pit stops, overtakes, grids and results.

No key is needed for finished sessions. The free tier allows about 30 requests a minute,
hence the throttle; everything is cached to parquet, so a session is only fetched once.
"""

from __future__ import annotations

import re

import pandas as pd

from data.cache import ParquetCache
from data.http import FetchError, JsonClient

BASE_URL = "https://api.openf1.org/v1"


class OpenF1Client:
    def __init__(self, cache: ParquetCache | None = None, http: JsonClient | None = None):
        self.cache = cache or ParquetCache()
        self.http = http or JsonClient(BASE_URL, min_interval_s=2.05)

    def _table(self, endpoint: str, session_key: int, refresh: bool = False) -> pd.DataFrame:
        def fetch() -> pd.DataFrame:
            rows = self.http.get(endpoint, {"session_key": session_key}) or []
            frame = pd.DataFrame(rows)
            # Parquet columns hold one type. Lists (qualifying times) and mixtures (gaps such
            # as 12.3 and "+1 LAP") are kept as text.
            for col in frame.columns:
                kinds = {type(v) for v in frame[col] if v is not None and v == v}
                if kinds & {list, dict} or (str in kinds and len(kinds) > 1):
                    frame[col] = frame[col].map(str)
            return frame

        return self.cache.get(f"openf1/{session_key}/{endpoint}", fetch, refresh=refresh)

    def sessions(self, year: int, *, refresh: bool = False) -> pd.DataFrame:
        return self.cache.get(
            f"openf1/sessions_{year}",
            lambda: pd.DataFrame(self.http.get("sessions", {"year": year}) or []),
            max_age_s=6 * 3600,
            refresh=refresh,
        )

    def session_key(self, year: int, location: str, session_name: str) -> int:
        """Key of e.g. ``(2027, "Sakhir", "Practice 2")``. Location or country may be given."""
        table = self.sessions(year)
        if table.empty:
            raise FetchError(f"OpenF1 lists no sessions for {year}")
        want = location.casefold()
        place = table[["location", "country_name", "circuit_short_name"]].apply(lambda col: col.str.casefold().eq(want))
        hit = table[place.any(axis=1) & table["session_name"].str.casefold().eq(session_name.casefold())]
        if "is_cancelled" in hit:
            hit = hit[~hit["is_cancelled"].fillna(False).astype(bool)]
        if hit.empty:
            raise FetchError(f"No {session_name!r} at {location!r} in {year} on OpenF1")
        return int(hit.iloc[-1]["session_key"])

    def drivers(self, session_key: int) -> pd.DataFrame:
        table = self._table("drivers", session_key)
        keep = {"driver_number": "driver_number", "name_acronym": "driver_id", "team_name": "team"}
        return table[list(keep)].rename(columns=keep) if len(table) else table

    def _with_codes(self, frame: pd.DataFrame, session_key: int) -> pd.DataFrame:
        if frame.empty:
            return frame
        codes = self.drivers(session_key).set_index("driver_number")["driver_id"]
        return frame.assign(driver_id=frame["driver_number"].map(codes))

    def laps(self, session_key: int) -> pd.DataFrame:
        """Tidy laps: driver_id, lap_number, lap_time_s, is_out_lap."""
        raw = self._with_codes(self._table("laps", session_key), session_key)
        if raw.empty:
            return pd.DataFrame(columns=["driver_id", "lap_number", "lap_time_s", "is_out_lap"])
        return pd.DataFrame(
            {
                "driver_id": raw["driver_id"],
                "lap_number": raw["lap_number"].astype(int),
                "lap_time_s": pd.to_numeric(raw["lap_duration"], errors="coerce"),
                "is_out_lap": raw["is_pit_out_lap"].fillna(False).astype(bool),
            }
        )

    def pit_stops(self, session_key: int) -> pd.DataFrame:
        """Tidy stops: driver_id, lap_number, stop_s (stationary time; missing if not measured)."""
        raw = self._with_codes(self._table("pit", session_key), session_key)
        if raw.empty:
            return pd.DataFrame(columns=["driver_id", "lap_number", "stop_s"])
        stop = raw["stop_duration"] if "stop_duration" in raw else pd.Series(index=raw.index)
        return pd.DataFrame(
            {
                "driver_id": raw["driver_id"],
                "lap_number": raw["lap_number"],
                "stop_s": pd.to_numeric(stop, errors="coerce"),
            }
        )

    def overtakes(self, session_key: int) -> pd.Series:
        """Raw on-track position swaps per driver. The game validates its own count (it drops
        passes on slow, pitting or failing cars), so official totals are lower."""
        raw = self._table("overtakes", session_key)
        if raw.empty:
            return pd.Series(dtype=int, name="overtakes")
        codes = self.drivers(session_key).set_index("driver_number")["driver_id"]
        return raw["overtaking_driver_number"].map(codes).value_counts().rename("overtakes")

    def results(self, session_key: int) -> pd.DataFrame:
        """driver_id, position (missing if unclassified), dnf, dns, dsq."""
        raw = self._with_codes(self._table("session_result", session_key), session_key)
        if raw.empty:
            return raw
        # Unclassified cars have no position, or sometimes a code such as "RT".
        raw = raw.assign(position=pd.to_numeric(raw["position"], errors="coerce"))
        # A qualifying disqualification is not flagged: the driver keeps their times but loses
        # the position and every lap.
        timed = raw["duration"].astype(str).str.contains(r"\d") if "duration" in raw else False
        struck = raw["position"].isna() & timed & raw["number_of_laps"].eq(0)
        raw = raw.assign(dsq=raw["dsq"].fillna(False).astype(bool) | struck)
        return raw[["driver_id", "position", "dnf", "dns", "dsq"]]

    def qualifying_times(self, session_key: int, *, refresh: bool = False) -> pd.DataFrame:
        """Best lap in each segment, in seconds: a row per driver, columns q1, q2, q3."""
        raw = self._with_codes(self._table("session_result", session_key, refresh), session_key)
        if raw.empty:
            return pd.DataFrame(columns=["q1", "q2", "q3"], dtype=float)
        rows = [re.findall(r"\d+\.?\d*|None|nan", str(text))[:3] for text in raw["duration"]]
        times = [[float(t) if t[0].isdigit() else float("nan") for t in (*r, *["nan"] * 3)][:3] for r in rows]
        return pd.DataFrame(times, index=pd.Index(raw["driver_id"]), columns=["q1", "q2", "q3"])

    def starting_grid(self, qualifying_key: int, *, refresh: bool = False) -> pd.DataFrame:
        """The grid, which OpenF1 files under the *qualifying* session's key."""
        raw = self._with_codes(self._table("starting_grid", qualifying_key, refresh), qualifying_key)
        return raw[["driver_id", "position"]] if len(raw) else raw

    def weather(self, session_key: int) -> pd.DataFrame:
        return self._table("weather", session_key)
