"""The whole pipeline from a terminal.

python -m engine.cli demo          # synthetic season, demo team, nothing saved
python -m engine.cli xp            # this weekend's xP, variance and tail risk
python -m engine.cli recommend     # ranked transfers for your saved team
python -m engine.cli chips         # season-long chip plan for your saved team
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
from pathlib import Path

from data.dataset import MOCK_DIR, load_dataset
from data.schemas import SchemaError
from engine.pipeline import Engine, Settings
from engine.transfers import CHIP_NAMES
from optimizer.recommend import Recommendation, chip_label
from optimizer.season import ChipSchedule
from state.team import DEFAULT_DB, TeamState, TeamStore, parse_state


@contextlib.contextmanager
def quiet_solver():
    """HiGHS sometimes writes a debug line straight to file descriptor 1. Hide it."""
    sys.stdout.flush()
    saved = os.dup(1)
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        yield
    finally:
        os.dup2(saved, 1)
        os.close(saved)
        os.close(null)


def print_recommendation(rec: Recommendation) -> None:
    print("\nTRANSFER PLANS (best first)")
    print(
        f"{'plan':<12} {'hit':>4} {'dxP now':>8} {'dxP hor.':>9} {'budget':>8} {'bank':>6} {'value':>7} {'beats hold':>11}  moves"
    )
    for p in rec.plans:
        moves = ", ".join(f"+{a}" for a in p.buys) + ("  " if p.buys else "") + ", ".join(f"-{a}" for a in p.sells)
        beats = "-" if p.n_transfers == 0 else f"{p.p_beats_hold:.0%}"
        print(
            f"{p.label:<12} {-p.hit_cost:>4} {p.delta_xp_now:>+8.1f} {p.delta_xp_horizon:>+9.1f} "
            f"{p.delta_budget:>+7.1f}M {p.bank_after:>6.1f} {p.delta_value:>+7.1f} {beats:>11}  {moves or 'keep the team'}"
            f"  (2x {p.boost})"
        )
    if rec.hit:
        print("\n" + rec.hit.text)
    if rec.chips:
        print("\nCHIPS THIS ROUND")
        for c in rec.chips:
            later = f"best later: {c.best_later:.0f} in round {c.best_later_round}" if c.best_later_round else ""
            print(f"  {CHIP_NAMES[c.chip]:<12} {c.gain_now:+6.1f}  {later}{'   <- play it now' if c.play_now else ''}")


def print_schedule(plan: ChipSchedule) -> None:
    print(f"\nCHIP PLAN ({plan.total_gain:+.0f} points over the season)")
    for chip, r in sorted(plan.assignment.items(), key=lambda kv: kv[1]):
        print(f"  round {r:>2}  {CHIP_NAMES[chip]:<12} {plan.gain[chip][plan.rounds.index(r)]:+.0f}")
    print("\nSEASON PATH")
    for w in plan.with_chips.weeks:
        moves = " ".join([f"+{a}" for a in w.buys] + [f"-{a}" for a in w.sells])
        print(
            f"  {w.round:>2} {chip_label(w.chip) if w.chip else '':<12} xP {w.expected_points:>5.0f}  "
            f"FT {w.free_transfers} hits {w.hits}  2x {w.boost}  ${w.team_value + w.bank:.1f}M  {moves}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["demo", "xp", "recommend", "chips"])
    parser.add_argument("--data", type=Path, help="folder of season CSVs (default: data/season, else the mock)")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--sims", type=int, default=10_000)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--round", type=int, help="for xp (default: your team's round)")
    args = parser.parse_args()
    demo = args.command == "demo"
    try:
        data = load_dataset(MOCK_DIR if demo else args.data)
    except SchemaError as exc:
        raise SystemExit(str(exc)) from exc
    engine = Engine(data)
    settings = Settings(n_sims=args.sims, horizon=args.horizon)
    team: TeamState | None = parse_state((MOCK_DIR / "team.json").read_text()) if demo else TeamStore(args.db).load()
    if team is None and args.command != "xp":
        raise SystemExit("No saved team yet. Set one up on the dashboard, or try `demo`.")
    if data.is_mock:
        print("Using SYNTHETIC data: prices, pace and past scores are invented.")
    round_ = args.round or (team.round if team else int(data.calendar["round"].min()))

    if args.command == "xp":
        weekend = engine.simulate(round_, settings=settings, weeks=1)[0]
        table = weekend.summary().sort_values("xp", ascending=False)
        table.insert(1, "price", [data.prices_for(round_)[a] for a in table.index])
        print(f"Round {round_}: {weekend.race.name}, {settings.n_sims:,} simulations")
        print(table.round(2).to_string())
        return
    assert team is not None
    print(
        f"Round {team.round}, {len(engine.rounds_from(team.round))} to go. Team: {' '.join(team.lineup)}, "
        f"bank ${team.bank}M, {team.free_transfers} free transfers"
    )
    with quiet_solver():
        weekends = engine.simulate(team.round, settings=settings)
        outlook = engine.outlook(team.round, weekends, settings)
        plan = engine.chip_schedule(outlook, team) if args.command in ("demo", "chips") else None
        rec = engine.recommend(outlook, team, settings, schedule=plan) if args.command != "chips" else None
    if rec:
        print_recommendation(rec)
    if plan:
        print_schedule(plan)


if __name__ == "__main__":
    main()
