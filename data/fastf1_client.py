"""FastF1: season schedule, session results and lap times, cached to parquet.

The schedule and results need no account. Since FastF1 3.10, lap timing comes from
Formula 1's authenticated live-timing service, so ``laps`` needs ``F1_USERNAME`` and
``F1_PASSWORD`` in the environment. Without them, use OpenF1 for laps (``data.ingest``
falls back to it by itself).
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from data.cache import ParquetCache


class TimingUnavailable(RuntimeError):
    """FastF1 could not serve lap timing (no F1 account, or not published yet)."""


class FastF1Client:
    def __init__(self, cache: ParquetCache | None = None):
        self.cache = cache or ParquetCache()

    def _fastf1(self):
        import fastf1  # slow to import, and optional for everything but this module

        raw = Path(self.cache.root) / "fastf1_raw"
        raw.mkdir(parents=True, exist_ok=True)
        fastf1.Cache.configure(cache_dir=str(raw))
        logging.getLogger("fastf1").setLevel(logging.ERROR)
        fastf1.set_log_level("ERROR")
        return fastf1

    def schedule(self, year: int) -> pd.DataFrame:
        def fetch() -> pd.DataFrame:
            events = self._fastf1().get_event_schedule(year, include_testing=False)
            return pd.DataFrame(
                {
                    "round": events["RoundNumber"].astype(int),
                    "name": events["EventName"],
                    "location": events["Location"],
                    "country": events["Country"],
                    "race_date": pd.to_datetime(events["EventDate"]).dt.strftime("%Y-%m-%d"),
                    "is_sprint": events["EventFormat"].str.contains("sprint"),
                }
            )

        return self.cache.get(f"fastf1/schedule_{year}", fetch, max_age_s=7 * 86400)

    def results(self, year: int, event: str | int, session: str) -> pd.DataFrame:
        """driver_id, team, grid, position, classified, status."""

        def fetch() -> pd.DataFrame:
            loaded = self._fastf1().get_session(year, event, session)
            loaded.load(laps=False, telemetry=False, weather=False, messages=False)
            table = loaded.results
            return pd.DataFrame(
                {
                    "driver_id": table["Abbreviation"],
                    "team": table["TeamName"],
                    "grid": pd.to_numeric(table["GridPosition"], errors="coerce"),
                    "position": pd.to_numeric(table["Position"], errors="coerce"),
                    "classified": table["ClassifiedPosition"].astype(str).str.isdigit(),
                    "status": table["Status"].astype(str),
                }
            )

        return self.cache.get(f"fastf1/{year}/{event}/{session}_results", fetch)

    def laps(self, year: int, event: str | int, session: str) -> pd.DataFrame:
        """Tidy laps with the same columns as :meth:`OpenF1Client.laps`."""

        def fetch() -> pd.DataFrame:
            fastf1 = self._fastf1()
            loaded = fastf1.get_session(year, event, session)
            loaded.load(laps=True, telemetry=False, weather=False, messages=False)
            try:
                laps = loaded.laps
            except fastf1.exceptions.DataNotLoadedError as exc:
                raise TimingUnavailable(
                    f"FastF1 has no lap timing for {year} {event} {session}. Set F1_USERNAME and "
                    "F1_PASSWORD, or use OpenF1."
                ) from exc
            return pd.DataFrame(
                {
                    "driver_id": laps["Driver"],
                    "lap_number": laps["LapNumber"].astype(int),
                    "lap_time_s": laps["LapTime"].dt.total_seconds(),
                    "is_out_lap": laps["PitOutTime"].notna(),
                }
            )

        return self.cache.get(f"fastf1/{year}/{event}/{session}_laps", fetch)
