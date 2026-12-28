"""Load a season's folder of CSV files into one checked object."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from data.schemas import RESULTS, SCHEMAS, STOPS, Schema, SchemaError, validate

MOCK_DIR = Path(__file__).parent / "mock"
SEASON_DIR = Path(__file__).parent / "season"  # your own files; not committed


def _empty(schema: Schema) -> pd.DataFrame:
    return pd.DataFrame(columns=list(schema.columns))


@dataclass(frozen=True)
class Dataset:
    drivers: pd.DataFrame
    constructors: pd.DataFrame
    calendar: pd.DataFrame
    prices: pd.DataFrame
    testing: pd.DataFrame
    source: Path
    results: pd.DataFrame = field(default_factory=lambda: _empty(RESULTS))  # this season so far
    stops: pd.DataFrame = field(default_factory=lambda: _empty(STOPS))

    @property
    def is_mock(self) -> bool:
        return self.source.resolve() == MOCK_DIR.resolve()

    @property
    def assets(self) -> tuple[str, ...]:
        return (*self.drivers["driver_id"], *self.constructors["constructor_id"])

    @property
    def names(self) -> dict[str, str]:
        return {
            **dict(zip(self.drivers["driver_id"], self.drivers["name"], strict=True)),
            **dict(zip(self.constructors["constructor_id"], self.constructors["name"], strict=True)),
        }

    def prices_for(self, round_: int) -> dict[str, float]:
        """The latest price of every asset at or before ``round_``."""
        table = self.prices[self.prices["round"] <= round_].sort_values("round")
        latest = table.groupby("asset_id")["price"].last()
        missing = [a for a in self.assets if a not in latest.index]
        if missing:
            raise SchemaError(f"prices: no price up to round {round_} for {', '.join(missing)}")
        return {a: float(latest[a]) for a in self.assets}

    def price_round(self, round_: int) -> int:
        """Which round's list :meth:`prices_for` is using, to warn when it is out of date."""
        known = self.prices.loc[self.prices["round"] <= round_, "round"]
        return int(known.max()) if len(known) else 0

    def points_history(self, before: int, window: int = 2) -> np.ndarray:
        """``(<=window, A)`` scores in the last rounds before ``before``, oldest first."""
        table = self.prices[(self.prices["round"] < before) & self.prices["points"].notna()]
        if "team" in table:
            now = self.drivers.set_index("driver_id")["constructor_id"]
            seat, theirs = table["asset_id"].map(now), table["team"].fillna("")
            table = table[seat.isna() | theirs.eq("") | theirs.eq(seat)]
        wide = table.pivot(index="round", columns="asset_id", values="points").sort_index()
        # The last rounds run, whether or not anyone here took part: a missed round is a gap.
        rounds = sorted(
            self.prices.loc[(self.prices["round"] < before) & self.prices["points"].notna(), "round"].unique()
        )
        return wide.reindex(index=rounds, columns=list(self.assets)).tail(window).to_numpy(float)

    def last_price(self, asset: str, round_: int) -> float:
        """What an asset sells for, even one that has left the grid."""
        table = self.prices[(self.prices["asset_id"] == asset) & (self.prices["round"] <= round_)]
        if table.empty:
            raise SchemaError(f"prices: {asset} never had one")
        return float(table.sort_values("round")["price"].iloc[-1])


def load_dataset(folder: Path | str | None = None) -> Dataset:
    """``folder``, else ``data/season`` if you have made one, else the synthetic mock season."""
    folder = Path(folder) if folder else (SEASON_DIR if (SEASON_DIR / "prices.csv").exists() else MOCK_DIR)
    frames = {}
    for name, schema in SCHEMAS.items():
        path = folder / f"{name}.csv"
        if not path.exists():
            if name == "testing_pace":
                frames[name] = pd.DataFrame(columns=list(schema.columns))
                continue
            raise SchemaError(f"{path} is missing")
        frames[name] = validate(pd.read_csv(path, keep_default_na=True, comment="#"), schema, path.name)
    data = Dataset(
        frames["drivers"],
        frames["constructors"],
        frames["calendar"].sort_values("round").reset_index(drop=True),
        frames["prices"],
        frames["testing_pace"],
        folder,
        _optional(folder / "results.csv", RESULTS),
        _optional(folder / "stops.csv", STOPS),
    )
    _cross_check(data)
    return data


def _optional(path: Path, schema: Schema) -> pd.DataFrame:
    return validate(pd.read_csv(path, comment="#"), schema, path.name) if path.exists() else _empty(schema)


def _cross_check(d: Dataset) -> None:
    drivers, cons = set(d.drivers["driver_id"]), set(d.constructors["constructor_id"])
    if drivers & cons:
        raise SchemaError(f"Used for both a driver and a constructor: {sorted(drivers & cons)}")
    per_team = d.drivers["constructor_id"].value_counts()
    if set(per_team.index) != cons or (per_team != 2).any():
        raise SchemaError("drivers.csv must list exactly two drivers for every constructor")
    for name, ids in (("prices.csv", d.prices["asset_id"]), ("testing_pace.csv", d.testing["driver_id"])):
        unknown = set(ids) - drivers - cons
        if unknown:
            raise SchemaError(f"{name}: unknown id(s) {', '.join(sorted(map(str, unknown)))}")
