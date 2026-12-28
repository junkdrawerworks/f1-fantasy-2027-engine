"""What the dashboard shows, worked out without Streamlit so it can be tested."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.dataset import Dataset
from engine.pricing import points_needed
from engine.rules import Rules
from engine.transfers import CHIP_NAMES
from optimizer.final_fix import FinalFix
from optimizer.recommend import Recommendation
from optimizer.season import ChipSchedule, Outlook
from simulator.field import BACK_OF_GRID, PIT_LANE, Overrides
from simulator.weekend import WeekendResult
from state.team import TeamState

WEEKEND_COLUMNS = {
    "driver": "Driver",
    "drop": "Grid drop",
    "back": "Back of grid",
    "pit": "Pit lane",
    "short": "Short run +s",
    "long": "Long run +s",
    "out": "Not racing",
}


def blank_weekend(data: Dataset) -> pd.DataFrame:
    """The editable table on the This weekend page, one row per driver."""
    n = len(data.drivers)
    return pd.DataFrame(
        {
            WEEKEND_COLUMNS["driver"]: data.drivers["driver_id"].tolist(),
            WEEKEND_COLUMNS["drop"]: np.zeros(n, int),
            WEEKEND_COLUMNS["back"]: np.zeros(n, bool),
            WEEKEND_COLUMNS["pit"]: np.zeros(n, bool),
            WEEKEND_COLUMNS["short"]: np.full(n, np.nan),
            WEEKEND_COLUMNS["long"]: np.full(n, np.nan),
            WEEKEND_COLUMNS["out"]: np.zeros(n, bool),
        }
    )


def with_practice(table: pd.DataFrame, practice: pd.DataFrame, lap_s: float) -> pd.DataFrame:
    """Fill the pace columns from a practice table (gaps in %), as seconds at ``lap_s``."""
    c = WEEKEND_COLUMNS
    by_driver = practice.set_index("driver_id")
    out = table.copy()
    for col, source in ((c["short"], "short_run_pct"), (c["long"], "long_run_pct")):
        out[col] = (out[c["driver"]].map(by_driver[source]) * lap_s / 100).round(3)
    return out


def read_weekend(
    table: pd.DataFrame, *, rain: float, safety_car: float, lap_s: float, practice_weight: float
) -> Overrides:
    """The table and sliders as simulator overrides."""
    c = WEEKEND_COLUMNS
    penalties: dict[str, int] = {}
    short: dict[str, float] = {}
    long: dict[str, float] = {}
    inactive = set()
    for row in table.to_dict("records"):
        driver = row[c["driver"]]
        if row[c["pit"]]:
            penalties[driver] = PIT_LANE
        elif row[c["back"]]:
            penalties[driver] = BACK_OF_GRID
        elif pd.notna(row[c["drop"]]) and row[c["drop"]] > 0:
            penalties[driver] = int(row[c["drop"]])
        if pd.notna(row[c["short"]]):
            short[driver] = 100 * float(row[c["short"]]) / lap_s
        if pd.notna(row[c["long"]]):
            long[driver] = 100 * float(row[c["long"]]) / lap_s
        if row[c["out"]]:
            inactive.add(driver)
    return Overrides(
        rain_prob=rain,
        safety_car_prob=safety_car,
        grid_penalties=penalties,
        short_run_pct=short,
        long_run_pct=long,
        practice_weight=practice_weight,
        inactive=frozenset(inactive),
    )


def read_grid(text: str, drivers: list[str]) -> dict[str, int]:
    """``"VER, NOR, ..."`` as driver -> slot. Every driver has to be there, once."""
    order = [part.strip().upper() for part in text.replace("\n", ",").split(",") if part.strip()]
    unknown, missing = [d for d in order if d not in drivers], [d for d in drivers if d not in order]
    if unknown or missing or len(set(order)) != len(order):
        found = [f"not a driver: {', '.join(unknown)}"] if unknown else []
        found += [f"missing: {', '.join(missing)}"] if missing else []
        raise ValueError(
            f"The grid needs all {len(drivers)} drivers once each. {'; '.join(found) or 'One is repeated'}"
        )
    return {d: i for i, d in enumerate(order, 1)}


def swaps_table(fix: FinalFix, top: int = 8) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Out": s.out, "In": s.into, "Gain": s.gain, "Better": 100 * s.p_better, "Bank": s.bank_after}
            for s in fix.swaps[:top]
        ],
        columns=["Out", "In", "Gain", "Better", "Bank"],
    )


def plans_table(rec: Recommendation) -> pd.DataFrame:
    """Best first. Every gain is against holding and after the hit."""
    return pd.DataFrame(
        [
            {
                "Plan": p.label,
                "In": ", ".join(p.buys) or "-",
                "Out": ", ".join(p.sells) or "-",
                "2x": p.boost,
                "ΔxP now": p.delta_xp_now,
                f"ΔxP {len(p.plan.weeks)} rounds": p.delta_xp_horizon,
                "Hit": -p.hit_cost,
                "Δbudget": p.delta_budget,
                "Bank": p.bank_after,
                "Value": p.delta_value,
                "Beats hold": np.nan if p.n_transfers == 0 or p.is_new_team else 100 * p.p_beats_hold,
            }
            for p in rec.plans
        ]
    )


def chips_now_table(rec: Recommendation, planned: bool) -> pd.DataFrame:
    """Each chip played this round. With a season plan, also what waiting is worth."""
    rows = []
    for c in rec.chips:
        row = {"Chip": CHIP_NAMES[c.chip], "Gain now": c.gain_now}
        if planned:
            row |= {
                "Best later": c.best_later if c.best_later_round else np.nan,
                "In round": c.best_later_round or "-",
                "Verdict": "Play it" if c.play_now else "Keep it",
            }
        rows.append(row)
    table = pd.DataFrame(rows)
    return table.astype({"In round": str}) if planned and rows else table


def forecast_table(
    data: Dataset, rules: Rules, outlook: Outlook, weekend: WeekendResult, team: TeamState | None
) -> pd.DataFrame:
    """xP, spread, tail risk and price outlook for every asset."""
    table = weekend.summary().reset_index()
    history = data.points_history(weekend.race.round, rules.price_window - 1)
    owned = set(team.lineup) if team else set()
    price = outlook.price[0]
    rise = []
    for i in range(len(table)):
        recent = [float(v) for v in history[:, i] if not np.isnan(v)]
        needed = points_needed(rules, float(price[i]), recent)
        rise.append(min(points for step, points in needed.items() if step > 0))
    return pd.DataFrame(
        {
            "Asset": table["asset_id"],
            "Name": table["asset_id"].map(data.names),
            "Kind": table["kind"],
            "In team": table["asset_id"].isin(owned),
            "Price $M": np.round(price, 1),
            "xP": table["xp"],
            "xP per $M": table["xp"] / price,
            "Variance": table["variance"],
            "SD": table["sd"],
            "P10": table["p10"],
            "P90": table["p90"],
            "Worst 10% avg": table["cvar10"],
            "Below zero": 100 * table["p_negative"],
            "DNF": 100 * table["p_dnf"],
            "Expected price change $M": outlook.price[1] - outlook.price[0],
            "Chance of a rise": 100 * outlook.price_rise_prob,
            "Points for a rise": rise,
        }
    )


def chip_table(schedule: ChipSchedule, data: Dataset) -> pd.DataFrame:
    """Long form for the heat map: chip, round, gain, whether the plan uses it there."""
    names = data.calendar.set_index("round")["circuit"]
    sprint = data.calendar.set_index("round")["is_sprint"]
    rows = []
    for chip, gains in schedule.gain.items():
        for t, r in enumerate(schedule.rounds):
            if np.isfinite(gains[t]):
                rows.append(
                    {
                        "Chip": CHIP_NAMES[chip],
                        "Round": r,
                        "Race": f"{r} {names[r]}{' (Sprint)' if sprint[r] else ''}",
                        "Points gained": float(gains[t]),
                        "Planned": schedule.assignment.get(chip) == r,
                    }
                )
    return pd.DataFrame(rows)


def path_table(schedule: ChipSchedule, data: Dataset) -> pd.DataFrame:
    names = data.calendar.set_index("round")["circuit"]
    return pd.DataFrame(
        [
            {
                "Round": w.round,
                "Race": names[w.round],
                "Chip": CHIP_NAMES.get(w.chip or "", ""),
                "In": ", ".join(w.buys),
                "Out": ", ".join(w.sells),
                "2x Boost": w.boost,
                "3x Boost": w.triple or "",
                "Free transfers": w.free_transfers,
                "Hits": w.hits,
                "xP": w.expected_points,
                "Budget $M": w.team_value + w.bank,
            }
            for w in schedule.with_chips.weeks
        ]
    )


def team_table(data: Dataset, team: TeamState, prices: dict[str, float]) -> pd.DataFrame:
    profit = team.profit(prices)
    return pd.DataFrame(
        [
            {
                "Asset": h.asset_id,
                "Name": data.names.get(h.asset_id, h.asset_id),
                "Bought in round": h.purchase_round,
                "Purchase $M": h.purchase_price,
                "Sells for $M": prices[h.asset_id],
                "Profit $M": profit[h.asset_id],
            }
            for h in team.holdings
        ]
    )
