"""The CSV files the engine reads, and checks that explain what is wrong with them."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class SchemaError(ValueError):
    pass


@dataclass(frozen=True)
class Column:
    kind: str  # "str", "int", "float", "bool"
    lo: float | None = None
    hi: float | None = None
    optional: bool = False  # the column may be missing, or cells may be blank


@dataclass(frozen=True)
class Schema:
    columns: dict[str, Column]
    key: tuple[str, ...]


DRIVERS = Schema(
    {
        "driver_id": Column("str"),
        "name": Column("str"),
        "constructor_id": Column("str"),
        "quali_pace_pct": Column("float", 0, 15),  # gap to the quickest car, % of lap time
        "race_pace_pct": Column("float", 0, 15),
        "pace_sd_pct": Column("float", 0, 5),  # how unsure that is
        "overtaking": Column("float", 0, 5),  # passes made relative to average
        "driver_dnf_prob": Column("float", 0, 1),  # driver error, per 305 km
        "popularity": Column("float", 0.001, 1000),  # Driver of the Day weight
    },
    ("driver_id",),
)
CONSTRUCTORS = Schema(
    {
        "constructor_id": Column("str"),
        "name": Column("str"),
        "mech_dnf_prob": Column("float", 0, 1),  # per car, per 305 km
        "pit_median_s": Column("float", 1.5, 10),
        "pit_sigma": Column("float", 0, 1),
        "pit_slow_prob": Column("float", 0, 1),
        "power_affinity_pct": Column("float", -2, 2),
    },
    ("constructor_id",),
)
CALENDAR = Schema(
    {
        "round": Column("int", 1, 30),
        "name": Column("str"),
        "circuit": Column("str"),
        "country": Column("str"),
        "race_date": Column("str"),
        "is_sprint": Column("bool"),
        "race_km": Column("float", 50, 400),
        "sprint_km": Column("float", 50, 200),
        "lap_km": Column("float", 2, 10),
        "overtaking": Column("float", 0, 5),
        "track_position": Column("float", 0, 10),
        "power_index": Column("float", -1, 1),
        "rain_prob": Column("float", 0, 1),
        "safety_car_prob": Column("float", 0, 1),
        "dnf_mult": Column("float", 0, 5),
        "pit_stops": Column("float", 1, 3),
    },
    ("round",),
)
#: The weekly F1 Fantasy price list: one row per asset per round. ``price`` is the price
#: that applies *to* that round. ``points`` is what the asset scored in it, once known;
#: the last two scores decide how close each asset is to its next price move.
PRICES = Schema(
    {
        "round": Column("int", 0, 30),
        "asset_id": Column("str"),
        "price": Column("float", 1, 60),
        "points": Column("float", -200, 400, optional=True),
        #: Who a driver raced for (constructor id). After a mid-season move the game sells the
        #: driver as a new asset, so points from the old seat do not count towards the new price.
        "team": Column("str", optional=True),
    },
    ("round", "asset_id"),
)
#: Pre-season test pace. One row per driver per test day (or per test).
TESTING = Schema(
    {
        "driver_id": Column("str"),
        "session": Column("str"),
        "laps": Column("int", 0, 400),
        "reference_lap_s": Column("float", 50, 150),  # quickest lap of the session
        "short_run_gap_s": Column("float", 0, 20, optional=True),
        "long_run_gap_s": Column("float", 0, 20, optional=True),
    },
    ("driver_id", "session"),
)
#: What happened, a row per driver per round (``python -m data.ingest results``). Gaps are % of
#: lap time to the quickest car, from :mod:`modeling.observations`.
RESULTS = Schema(
    {
        "round": Column("int", 1, 30),
        "driver_id": Column("str"),
        "team": Column("str"),  # constructor id: who they drove for that day
        "quali_position": Column("float", 1, 30, optional=True),
        "grid": Column("float", 1, 30, optional=True),
        "finish": Column("float", 1, 30, optional=True),  # blank if not classified
        "started": Column("bool"),
        "quali_gap_pct": Column("float", 0, 50, optional=True),
        "race_gap_pct": Column("float", 0, 50, optional=True),
    },
    ("round", "driver_id"),
)
STOPS = Schema(
    {
        "round": Column("int", 1, 30),
        "team": Column("str"),
        "driver_id": Column("str"),
        "stop_s": Column("float", 0, 3600),
    },
    (),
)
#: The official game, a row per asset per round it was on sale.
GAME = Schema(
    {
        "round": Column("int", 1, 30),
        "asset_id": Column("str"),
        "team": Column("str"),  # constructor id; the asset itself for constructors
        "price": Column("float", 1, 60),
        "points": Column("float", -200, 400, optional=True),
        "points_no_negative": Column("float", -200, 400, optional=True),
        "race_points": Column("float", -200, 400, optional=True),
        "picked_pct": Column("float", 0, 100, optional=True),  # of all players' teams
        "boosted_pct": Column("float", 0, 100, optional=True),
    },
    ("round", "asset_id"),
)
SCHEMAS = {
    "drivers": DRIVERS,
    "constructors": CONSTRUCTORS,
    "calendar": CALENDAR,
    "prices": PRICES,
    "testing_pace": TESTING,
}

_TRUE, _FALSE = {"true", "1", "yes", "y"}, {"false", "0", "no", "n"}


def validate(frame: pd.DataFrame, schema: Schema, name: str) -> pd.DataFrame:
    """A typed copy with the schema's columns, or a :class:`SchemaError` naming the row."""
    out: dict[str, pd.Series] = {}
    for col, spec in schema.columns.items():
        if col not in frame:
            if spec.optional:
                out[col] = pd.Series("" if spec.kind == "str" else float("nan"), index=frame.index)
                continue
            raise SchemaError(f"{name}: column {col!r} is missing")
        raw = frame[col]
        blank = raw.isna() | raw.astype(str).str.strip().eq("")
        if blank.any() and not spec.optional:
            raise SchemaError(f"{name}: {col!r} is blank on line {_line(blank)}")
        if spec.kind == "str":
            out[col] = raw.astype(str).str.strip().mask(blank, "")
            continue
        if spec.kind == "bool":
            text = raw.astype(str).str.strip().str.lower().str.replace(r"\.0$", "", regex=True)
            bad = ~text.isin(_TRUE | _FALSE)
            if bad.any():
                raise SchemaError(f"{name}: {col!r} must be true or false (line {_line(bad)})")
            out[col] = text.isin(_TRUE)
            continue
        number = pd.to_numeric(raw, errors="coerce")
        bad = number.isna() & ~blank
        if bad.any():
            raise SchemaError(f"{name}: {col!r} is not a number on line {_line(bad)}")
        for limit, wrong in ((spec.lo, number < (spec.lo or 0)), (spec.hi, number > (spec.hi or 0))):
            if limit is not None and wrong.any():
                raise SchemaError(f"{name}: {col!r} must be between {spec.lo} and {spec.hi} (line {_line(wrong)})")
        if spec.kind == "int":
            if (number % 1 != 0).any():
                raise SchemaError(f"{name}: {col!r} must be a whole number")
            number = number.astype(int)
        out[col] = number
    result = pd.DataFrame(out)
    twice = result.duplicated(list(schema.key)) if schema.key else pd.Series(False, index=result.index)
    if twice.any():
        raise SchemaError(f"{name}: duplicate {'/'.join(schema.key)} on line {_line(twice)}")
    return result.reset_index(drop=True)


def _line(mask: pd.Series) -> int:
    """Line number in the file: 1-based, after the header."""
    return int(mask.to_numpy().argmax()) + 2
