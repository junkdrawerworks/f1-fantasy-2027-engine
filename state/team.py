"""The saved team: line-up, purchase prices, bank, free transfers, chips and history.

``commit`` records the line-up for a round and rolls the state on to the next one, applying
the carry-over rule, the hit count and the one-week chips. ``undo`` takes the last commit
back. The game sells at the full market price, so net sell value is simply the sum of
current prices; purchase prices are kept to show the profit on each asset.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Mapping
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from engine.rules import Rules
from engine.transfers import (
    CHIP_NAMES,
    FINAL_FIX,
    LIMITLESS,
    TRIPLE,
    chip_available,
    hits,
    net_transfers,
    next_free_transfers,
)

DEFAULT_DB = Path(__file__).parent / "team.sqlite"


class StateError(ValueError):
    """A move the game would not allow."""


@dataclass(frozen=True)
class Holding:
    asset_id: str
    purchase_price: float
    purchase_round: int


@dataclass(frozen=True)
class TeamState:
    season: int
    round: int  # the round you are now picking for
    holdings: tuple[Holding, ...]
    bank: float
    free_transfers: int
    first_race: bool = False  # no race completed yet, so transfers are unlimited
    chips_used: Mapping[str, int] = field(default_factory=dict)  # chip -> round (0: not known)

    @property
    def lineup(self) -> tuple[str, ...]:
        return tuple(h.asset_id for h in self.holdings)

    def sell_value(self, prices: Mapping[str, float]) -> float:
        return round(sum(prices[a] for a in self.lineup), 1)

    def budget(self, prices: Mapping[str, float]) -> float:
        """What you could spend if you sold everything: your cost cap today."""
        return round(self.sell_value(prices) + self.bank, 1)

    def profit(self, prices: Mapping[str, float]) -> dict[str, float]:
        return {h.asset_id: round(prices[h.asset_id] - h.purchase_price, 1) for h in self.holdings}

    def chips_left(self, all_chips: Iterable[str]) -> tuple[str, ...]:
        return tuple(c for c in all_chips if chip_available(c, self.chips_used, first_race=self.first_race))


@dataclass(frozen=True)
class Commit:
    round: int
    buys: tuple[str, ...]
    sells: tuple[str, ...]
    scoring_lineup: tuple[str, ...]
    boost: str
    triple: str | None
    chip: str | None
    transfers: int
    hits: int
    bank_after: float
    expected_points: float | None = None
    actual_points: float | None = None


SCHEMA = """
CREATE TABLE IF NOT EXISTS team (id INTEGER PRIMARY KEY CHECK (id = 1), season INTEGER, round INTEGER,
    bank REAL, free_transfers INTEGER, first_race INTEGER);
CREATE TABLE IF NOT EXISTS holdings (asset_id TEXT PRIMARY KEY, purchase_price REAL, purchase_round INTEGER);
CREATE TABLE IF NOT EXISTS chips_used (chip TEXT PRIMARY KEY, round INTEGER);
CREATE TABLE IF NOT EXISTS commits (round INTEGER PRIMARY KEY, entry TEXT, state_before TEXT);
"""


def check_lineup(rules: Rules, lineup: Iterable[str], drivers: Iterable[str]) -> None:
    lineup, drivers = list(lineup), set(drivers)
    if len(set(lineup)) != len(lineup):
        raise StateError("The same asset is in the team twice")
    n = sum(a in drivers for a in lineup)
    if n != rules.n_drivers or len(lineup) - n != rules.n_constructors:
        raise StateError(
            f"A team is {rules.n_drivers} drivers and {rules.n_constructors} constructors "
            f"(got {n} and {len(lineup) - n})"
        )


def apply_transfers(
    rules: Rules,
    state: TeamState,
    lineup: Iterable[str],
    prices: Mapping[str, float],
    drivers: Iterable[str],
    *,
    boost: str,
    chip: str | None = None,
    triple: str | None = None,
    final_fix: tuple[str, str] | None = None,
    expected_points: float | None = None,
) -> tuple[TeamState, Commit]:
    """The state after committing ``lineup`` for ``state.round``. Pure: nothing is saved.

    ``final_fix`` is ``(out, in)`` and only valid with that chip; like a Limitless team, the
    swap counts for one race and then your own line-up comes back.
    """
    lineup, drivers = tuple(lineup), set(drivers)
    check_lineup(rules, lineup, drivers)
    missing = [a for a in (*lineup, *state.lineup) if a not in prices]
    if missing:
        raise StateError(f"No current price for {', '.join(sorted(set(missing)))}")
    if chip and not chip_available(chip, state.chips_used, first_race=state.first_race):
        name = CHIP_NAMES[chip]
        raise StateError(
            f"{name} has already been used" if chip in state.chips_used else f"{name} is not available yet"
        )
    if boost not in lineup or boost not in drivers:
        raise StateError("The 2x Boost must go to a driver in the team")
    if (chip == TRIPLE) != (triple is not None):
        raise StateError("Name a 3x driver if, and only if, you play the 3x Boost chip")
    if triple is not None and (triple not in lineup or triple not in drivers or triple == boost):
        raise StateError("The 3x Boost must go to a driver in the team other than the 2x one")

    old = set(state.lineup)
    buys = tuple(a for a in lineup if a not in old)
    sells = tuple(a for a in state.lineup if a not in lineup)
    n = net_transfers(old, lineup)
    n_hits = hits(n, state.free_transfers, chip, first_race=state.first_race)
    cash = round(state.bank + sum(prices[a] for a in sells) - sum(prices[a] for a in buys), 1)
    if chip != LIMITLESS and cash < 0:
        raise StateError(f"Over budget by ${-cash:.1f}M")

    scoring = lineup
    if (chip == FINAL_FIX) != (final_fix is not None):
        raise StateError("Name the swap if, and only if, you play Final Fix")
    if final_fix is not None:
        out, into = final_fix
        if out not in lineup or into in lineup or (out in drivers) != (into in drivers):
            raise StateError("Final Fix swaps one asset you hold for one of the same kind you do not")
        if prices[into] > prices[out] + cash + 1e-9:
            raise StateError("Not enough budget for that Final Fix")
        scoring = tuple(into if a == out else a for a in lineup)

    if chip == LIMITLESS:
        holdings, bank = state.holdings, state.bank  # last week's team comes back
    else:
        kept = {h.asset_id: h for h in state.holdings}
        holdings = tuple(kept.get(a) or Holding(a, prices[a], state.round) for a in lineup)
        bank = cash
    after = TeamState(
        season=state.season,
        round=state.round + 1,
        holdings=holdings,
        bank=bank,
        free_transfers=next_free_transfers(rules, n, state.free_transfers, chip, first_race=state.first_race),
        first_race=False,
        chips_used={**state.chips_used, **({chip: state.round} if chip else {})},
    )
    entry = Commit(
        round=state.round,
        buys=buys,
        sells=sells,
        scoring_lineup=scoring,
        boost=boost,
        triple=triple,
        chip=chip,
        transfers=n,
        hits=n_hits,
        bank_after=bank,
        expected_points=expected_points,
    )
    return after, entry


class TeamStore:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def load(self) -> TeamState | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM team").fetchone()
            if row is None:
                return None
            held = db.execute("SELECT * FROM holdings ORDER BY rowid").fetchall()
            chips = db.execute("SELECT * FROM chips_used").fetchall()
        return TeamState(
            season=row["season"],
            round=row["round"],
            holdings=tuple(Holding(**dict(h)) for h in held),
            bank=row["bank"],
            free_transfers=row["free_transfers"],
            first_race=bool(row["first_race"]),
            chips_used={c["chip"]: c["round"] for c in chips},
        )

    def save(self, state: TeamState) -> None:
        """Replace the current state (first set-up, or an edit by hand). History is kept."""
        with closing(self._connect()) as db, db:
            self._write(db, state)

    @staticmethod
    def _write(db: sqlite3.Connection, s: TeamState) -> None:
        for table in ("team", "holdings", "chips_used"):
            db.execute(f"DELETE FROM {table}")
        db.execute(
            "INSERT INTO team VALUES (1, ?, ?, ?, ?, ?)",
            (s.season, s.round, s.bank, s.free_transfers, int(s.first_race)),
        )
        db.executemany(
            "INSERT INTO holdings VALUES (?, ?, ?)",
            [(h.asset_id, h.purchase_price, h.purchase_round) for h in s.holdings],
        )
        db.executemany("INSERT INTO chips_used VALUES (?, ?)", list(s.chips_used.items()))

    def commit(self, rules: Rules, lineup, prices, drivers, **kw) -> tuple[TeamState, Commit]:
        """Apply this round's transfers and roll on to the next round, in one transaction."""
        state = self.load()
        if state is None:
            raise StateError("Set up your team first")
        after, entry = apply_transfers(rules, state, lineup, prices, drivers, **kw)
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO commits VALUES (?, ?, ?)",
                (state.round, json.dumps(asdict(entry)), dump_state(state)),
            )
            self._write(db, after)
        return after, entry

    def undo(self) -> TeamState:
        """Take back the most recent commit."""
        with closing(self._connect()) as db, db:
            row = db.execute("SELECT * FROM commits ORDER BY round DESC LIMIT 1").fetchone()
            if row is None:
                raise StateError("Nothing to undo")
            before = parse_state(row["state_before"])
            self._write(db, before)
            db.execute("DELETE FROM commits WHERE round = ?", (row["round"],))
        return before

    def history(self) -> list[Commit]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT entry FROM commits ORDER BY round").fetchall()
        out = []
        for row in rows:
            raw: dict[str, Any] = json.loads(row["entry"])
            raw |= {k: tuple(v) for k, v in raw.items() if isinstance(v, list)}
            out.append(Commit(**raw))
        return out

    def record_points(self, round_: int, points: float) -> None:
        """Your actual score for a committed round, net of hits, for the history page."""
        with closing(self._connect()) as db, db:
            row = db.execute("SELECT entry FROM commits WHERE round = ?", (round_,)).fetchone()
            if row is None:
                raise StateError(f"Round {round_} was never committed")
            entry = {**json.loads(row["entry"]), "actual_points": float(points)}
            db.execute("UPDATE commits SET entry = ? WHERE round = ?", (json.dumps(entry), round_))

    def reset(self) -> None:
        with closing(self._connect()) as db, db:
            for table in ("team", "holdings", "chips_used", "commits"):
                db.execute(f"DELETE FROM {table}")


def dump_state(state: TeamState) -> str:
    """JSON for backup or moving to another machine."""
    return json.dumps(asdict(state), indent=2)


def parse_state(text: str) -> TeamState:
    raw = json.loads(text)
    raw["holdings"] = tuple(Holding(**h) for h in raw["holdings"])
    return TeamState(**raw)
