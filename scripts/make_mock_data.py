"""Write the synthetic 2027 season to ``data/mock``.

    python -m scripts.make_mock_data

Real: the calendar, the ten Sprint venues, race distances, line-ups and circuit lengths.
Invented: every pace, reliability and pit-stop number, the circuit traits, all prices and
the scores of rounds 1-3. They are shaped like 2026 so that the output is plausible, but
they are not a forecast. The seed is fixed, so the files are reproducible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.dataset import MOCK_DIR
from engine.pricing import price_step
from engine.rules import Rules
from simulator.field import Field, Race
from simulator.weekend import simulate_weekend
from state.team import Holding, TeamState, dump_state

SEED = 27
ROUNDS_RUN = 3
#: Bought before round 1 and never changed since: a team with room to improve.
DEMO_TEAM = ("HAM", "LAW", "LIN", "GAS", "PER", "MCL", "VRB")

# id, name, team, qualifying gap %, race gap %, overtaking, driver-error DNF, popularity
DRIVERS = [
    ("ANT", "Kimi Antonelli", "MER", 0.12, 0.10, 0.95, 0.035, 5.0),
    ("RUS", "George Russell", "MER", 0.20, 0.22, 0.95, 0.030, 3.0),
    ("LEC", "Charles Leclerc", "FER", 0.36, 0.38, 1.05, 0.040, 6.0),
    ("HAM", "Lewis Hamilton", "FER", 0.38, 0.34, 1.05, 0.030, 7.0),
    ("NOR", "Lando Norris", "MCL", 0.34, 0.33, 1.05, 0.040, 5.0),
    ("PIA", "Oscar Piastri", "MCL", 0.44, 0.43, 1.05, 0.035, 4.0),
    ("VER", "Max Verstappen", "RBR", 0.32, 0.22, 1.05, 0.030, 9.0),
    ("HAD", "Isack Hadjar", "RBR", 0.66, 0.66, 1.00, 0.055, 2.0),
    ("LAW", "Liam Lawson", "VRB", 1.10, 1.02, 1.20, 0.045, 1.5),
    ("LIN", "Arvid Lindblad", "VRB", 1.12, 1.16, 1.00, 0.070, 1.5),
    ("GAS", "Pierre Gasly", "ALP", 1.25, 1.24, 0.90, 0.040, 1.5),
    ("COL", "Franco Colapinto", "ALP", 1.52, 1.48, 1.00, 0.060, 3.0),
    ("HUL", "Nico Hülkenberg", "AUD", 1.38, 1.36, 1.05, 0.045, 1.5),
    ("BOR", "Gabriel Bortoleto", "AUD", 1.36, 1.36, 1.05, 0.055, 1.5),
    ("BEA", "Oliver Bearman", "HAA", 1.70, 1.64, 0.95, 0.065, 1.5),
    ("CAM", "Rafael Câmara", "HAA", 1.98, 1.94, 1.00, 0.080, 1.2),
    ("SAI", "Carlos Sainz", "WIL", 1.72, 1.66, 0.95, 0.040, 2.0),
    ("ALB", "Alexander Albon", "WIL", 1.88, 1.86, 0.90, 0.055, 1.5),
    ("ALO", "Fernando Alonso", "AMR", 2.20, 2.10, 1.00, 0.045, 4.0),
    ("STR", "Lance Stroll", "AMR", 2.62, 2.50, 1.10, 0.070, 0.8),
    ("PER", "Sergio Pérez", "CAD", 2.50, 2.38, 0.85, 0.055, 1.5),
    ("BOT", "Valtteri Bottas", "CAD", 2.66, 2.54, 1.00, 0.050, 1.2),
]  # fmt: skip

# id, name, mechanical DNF, pit median s, pit sigma, fumble chance, power-track affinity %
CONSTRUCTORS = [
    ("MER", "Mercedes", 0.05, 2.46, 0.075, 0.13, 0.05),
    ("FER", "Ferrari", 0.06, 2.42, 0.080, 0.12, -0.06),
    ("MCL", "McLaren", 0.09, 2.52, 0.090, 0.20, 0.02),
    ("RBR", "Red Bull Racing", 0.09, 2.50, 0.070, 0.13, 0.03),
    ("VRB", "Racing Bulls", 0.09, 2.44, 0.085, 0.13, 0.00),
    ("ALP", "Alpine", 0.08, 2.70, 0.090, 0.14, 0.06),
    ("AUD", "Audi", 0.11, 2.46, 0.085, 0.13, -0.05),
    ("HAA", "Haas F1 Team", 0.09, 3.10, 0.100, 0.20, 0.00),
    ("WIL", "Williams", 0.12, 2.66, 0.100, 0.20, 0.08),
    ("AMR", "Aston Martin", 0.20, 2.62, 0.090, 0.20, -0.08),
    ("CAD", "Cadillac", 0.19, 3.25, 0.110, 0.24, 0.00),
]

# round, name, circuit, country, race day, sprint, lap km, overtaking, track position,
# power index, rain, safety car, DNF multiplier, stops
CALENDAR = [
    (1, "Bahrain Grand Prix", "Sakhir", "Bahrain", "2027-03-14", 1, 5.412, 1.15, 0.80, 0.2, 0.01, 0.35, 0.9, 1.9),
    (2, "Saudi Arabian Grand Prix", "Jeddah", "Saudi Arabia", "2027-03-21", 0, 6.174, 0.95, 1.00, 0.5, 0.01, 0.65, 1.1, 1.1),
    (3, "Australian Grand Prix", "Melbourne", "Australia", "2027-04-04", 1, 5.278, 1.00, 1.05, 0.1, 0.25, 0.60, 1.2, 1.3),
    (4, "Japanese Grand Prix", "Suzuka", "Japan", "2027-04-11", 1, 5.807, 0.80, 1.35, -0.4, 0.30, 0.40, 0.9, 1.3),
    (5, "Chinese Grand Prix", "Shanghai", "China", "2027-04-18", 0, 5.451, 1.10, 0.95, 0.1, 0.20, 0.40, 0.9, 1.3),
    (6, "Miami Grand Prix", "Miami", "United States", "2027-05-02", 0, 5.412, 1.05, 0.95, 0.3, 0.25, 0.50, 1.0, 1.2),
    (7, "Canadian Grand Prix", "Montreal", "Canada", "2027-05-23", 1, 4.361, 1.05, 0.85, 0.5, 0.35, 0.60, 1.2, 1.5),
    (8, "Monaco Grand Prix", "Monaco", "Monaco", "2027-06-06", 1, 3.337, 0.30, 2.60, -0.9, 0.20, 0.55, 1.2, 1.3),
    (9, "Portuguese Grand Prix", "Portimao", "Portugal", "2027-06-20", 0, 4.653, 1.00, 1.05, -0.1, 0.10, 0.40, 0.9, 1.4),
    (10, "British Grand Prix", "Silverstone", "United Kingdom", "2027-07-04", 1, 5.891, 1.05, 0.95, -0.2, 0.30, 0.50, 1.0, 1.6),
    (11, "Austrian Grand Prix", "Spielberg", "Austria", "2027-07-11", 0, 4.326, 1.10, 0.95, 0.4, 0.25, 0.40, 0.9, 1.9),
    (12, "Belgian Grand Prix", "Spa-Francorchamps", "Belgium", "2027-07-25", 0, 7.004, 1.15, 0.80, 0.4, 0.40, 0.45, 0.9, 1.4),
    (13, "Hungarian Grand Prix", "Budapest", "Hungary", "2027-08-01", 0, 4.381, 0.85, 1.35, -0.7, 0.25, 0.30, 0.8, 1.9),
    (14, "Italian Grand Prix", "Monza", "Italy", "2027-09-05", 1, 5.793, 1.15, 0.80, 1.0, 0.15, 0.45, 0.9, 1.3),
    (15, "Spanish Grand Prix", "Madrid", "Spain", "2027-09-12", 0, 5.416, 0.65, 1.60, 0.0, 0.10, 0.55, 1.1, 1.2),
    (16, "Azerbaijan Grand Prix", "Baku", "Azerbaijan", "2027-09-26", 0, 6.003, 0.95, 0.80, 0.6, 0.05, 0.65, 1.3, 1.3),
    (17, "Turkish Grand Prix", "Istanbul", "Türkiye", "2027-10-03", 0, 5.338, 1.10, 0.90, -0.1, 0.35, 0.40, 0.9, 1.6),
    (18, "Singapore Grand Prix", "Singapore", "Singapore", "2027-10-10", 0, 4.927, 0.60, 1.60, -0.7, 0.35, 0.70, 1.2, 1.2),
    (19, "United States Grand Prix", "Austin", "United States", "2027-10-24", 0, 5.513, 0.85, 1.00, 0.0, 0.15, 0.40, 0.9, 1.5),
    (20, "Mexico City Grand Prix", "Mexico City", "Mexico", "2027-10-31", 0, 4.304, 0.85, 0.85, 0.5, 0.15, 0.45, 1.1, 1.5),
    (21, "São Paulo Grand Prix", "São Paulo", "Brazil", "2027-11-07", 1, 4.309, 1.15, 0.75, 0.1, 0.45, 0.60, 1.2, 1.6),
    (22, "Las Vegas Grand Prix", "Las Vegas", "United States", "2027-11-20", 0, 6.201, 1.60, 0.65, 0.8, 0.05, 0.50, 1.1, 1.3),
    (23, "Qatar Grand Prix", "Lusail", "Qatar", "2027-12-05", 1, 5.419, 0.70, 1.35, -0.3, 0.02, 0.45, 0.9, 1.8),
    (24, "Abu Dhabi Grand Prix", "Yas Marina", "United Arab Emirates", "2027-12-12", 1, 5.281, 0.85, 1.10, 0.1, 0.01, 0.35, 0.8, 1.3),
]  # fmt: skip
CALENDAR_COLUMNS = [
    "round",
    "name",
    "circuit",
    "country",
    "race_date",
    "is_sprint",
    "lap_km",
    "overtaking",
    "track_position",
    "power_index",
    "rain_prob",
    "safety_car_prob",
    "dnf_mult",
    "pit_stops",
]


def tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    drivers = pd.DataFrame(
        DRIVERS,
        columns=[
            "driver_id",
            "name",
            "constructor_id",
            "quali_pace_pct",
            "race_pace_pct",
            "overtaking",
            "driver_dnf_prob",
            "popularity",
        ],
    )
    drivers.insert(5, "pace_sd_pct", 0.27)
    cons = pd.DataFrame(
        CONSTRUCTORS,
        columns=[
            "constructor_id",
            "name",
            "mech_dnf_prob",
            "pit_median_s",
            "pit_sigma",
            "pit_slow_prob",
            "power_affinity_pct",
        ],
    )
    calendar = pd.DataFrame(CALENDAR, columns=CALENDAR_COLUMNS)
    calendar["is_sprint"] = calendar["is_sprint"].astype(bool)
    # 290 km everywhere for 2027 except Monaco, reported as staying at 260 km.
    calendar.insert(6, "race_km", np.where(calendar["circuit"] == "Monaco", 260.0, 290.0))
    calendar.insert(7, "sprint_km", 100.0)
    return drivers, cons, calendar


def main() -> None:
    rng = np.random.default_rng(SEED)
    rules = Rules()
    drivers, cons, calendar = tables()
    field = Field.from_frames(drivers, cons)
    races = [Race.from_row(r) for _, r in calendar.iterrows()]
    n_d = len(drivers)

    # Opening prices: roughly fair for an average weekend, with noise so value exists.
    average = np.mean([simulate_weekend(field, r, rules, n=2000, seed=SEED).xp for r in races], axis=0)
    fair = np.r_[5.4 + 0.62 * np.maximum(average[:n_d], 0), 5.5 + 0.31 * np.maximum(average[n_d:], 0)]
    price = np.round(np.clip(fair * rng.normal(1, 0.07, len(fair)), 4.5, 30), 1)

    rows, scores = [], []
    for race in races[:ROUNDS_RUN]:
        week = simulate_weekend(field, race, rules, n=50, seed=SEED)
        points = week.points[int(rng.integers(50))]
        rows += [(race.round, a, p, s) for a, p, s in zip(field.assets, price, points, strict=True)]
        scores.append(points)
        price = np.round(price + price_step(rules, price, np.mean(scores[-3:], axis=0)), 1)
    rows += [(ROUNDS_RUN + 1, a, p, None) for a, p in zip(field.assets, price, strict=True)]
    prices = pd.DataFrame(rows, columns=["round", "asset_id", "price", "points"])
    prices["points"] = prices["points"].astype("Int64")

    days = []
    for day in range(1, 4):
        for _, d in drivers.iterrows():
            if rng.random() < 0.35:
                continue  # team-mates share the car
            days.append(
                (
                    d.driver_id,
                    f"Bahrain test day {day}",
                    int(rng.integers(35, 95)),
                    92.4,
                    round(max(0, d.quali_pace_pct + rng.normal(0, 0.45)) * 0.924, 3),
                    round(max(0, d.race_pace_pct + rng.normal(0, 0.45)) * 0.924, 3),
                )
            )
    testing = pd.DataFrame(
        days, columns=["driver_id", "session", "laps", "reference_lap_s", "short_run_gap_s", "long_run_gap_s"]
    )

    opening = prices[prices["round"] == 1].set_index("asset_id")["price"]
    team = TeamState(
        season=2027,
        round=ROUNDS_RUN + 1,
        holdings=tuple(Holding(a, float(opening[a]), 1) for a in DEMO_TEAM),
        bank=round(rules.cost_cap - float(opening[list(DEMO_TEAM)].sum()), 1),
        free_transfers=2,
    )
    if team.bank < 0:
        raise SystemExit(f"The demo team is ${-team.bank:.1f}M over the cap")

    MOCK_DIR.mkdir(parents=True, exist_ok=True)
    note = "# SYNTHETIC mock data written by scripts/make_mock_data.py. Not a forecast.\n"
    for name, frame in (
        ("drivers", drivers),
        ("constructors", cons),
        ("calendar", calendar),
        ("prices", prices),
        ("testing_pace", testing),
    ):
        (MOCK_DIR / f"{name}.csv").write_text(note + frame.to_csv(index=False))
    (MOCK_DIR / "team.json").write_text(dump_state(team) + "\n")
    print(f"Wrote {MOCK_DIR} (demo team bank: ${team.bank}M)")


if __name__ == "__main__":
    main()
