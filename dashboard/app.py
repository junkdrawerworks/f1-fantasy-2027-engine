"""F1 Fantasy engine: the local dashboard.

streamlit run dashboard/app.py
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `streamlit run` puts dashboard/ on the path, not the repo
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard import logic  # noqa: E402
from data.dataset import MOCK_DIR, SEASON_DIR, Dataset, load_dataset  # noqa: E402
from data.history import qualifying  # noqa: E402
from data.http import FetchError  # noqa: E402
from data.ingest import import_prices, init  # noqa: E402
from data.openf1_client import OpenF1Client  # noqa: E402
from data.schemas import SchemaError  # noqa: E402
from engine.pipeline import Engine, Settings  # noqa: E402
from engine.transfers import CHIP_NAMES, CHIPS, FINAL_FIX, LIMITLESS, TRIPLE  # noqa: E402
from optimizer.final_fix import FinalFix  # noqa: E402
from optimizer.milp import Infeasible  # noqa: E402
from optimizer.season import ChipSchedule, Outlook  # noqa: E402
from simulator.field import Overrides  # noqa: E402
from simulator.weekend import WeekendResult  # noqa: E402
from state.team import (  # noqa: E402
    DEFAULT_DB,
    Holding,
    StateError,
    TeamState,
    TeamStore,
    apply_transfers,
    check_lineup,
    dump_state,
    parse_state,
)

DB_PATH = Path(os.environ.get("F1E_DB", DEFAULT_DB))
DEFAULT_SIMS = int(os.environ.get("F1E_SIMS", 10_000))
ONE = st.column_config.NumberColumn(format="%.1f")
SIGNED = st.column_config.NumberColumn(format="%+.1f")
PERCENT = st.column_config.NumberColumn(format="%.0f%%")

st.set_page_config(page_title="F1 Fantasy engine", page_icon="🏁", layout="wide")


# ----------------------------------------------------------------- cached computation


def data_key() -> str:
    folder = SEASON_DIR if (SEASON_DIR / "prices.csv").exists() else MOCK_DIR
    return f"{folder}|" + "|".join(str(p.stat().st_mtime_ns) for p in sorted(folder.glob("*.csv")))


@st.cache_resource(max_entries=4)
def get_engine(key: str) -> Engine:
    return Engine(load_dataset(key.split("|")[0]))


@st.cache_resource(max_entries=80, show_spinner=False)
def get_weekend(
    key: str, round_: int, ahead: int, n: int, seed: int, _overrides: Overrides | None, tag: str
) -> WeekendResult:
    """One simulated round. ``tag`` stands in for the overrides in the cache key."""
    return get_engine(key).simulate_round(round_, ahead, overrides=_overrides, settings=Settings(n_sims=n, seed=seed))


def get_outlook(key: str, round_: int, s: Settings, overrides: Overrides) -> Outlook:
    engine = get_engine(key)
    rounds = [r.round for r in engine.rounds_from(round_)]
    # Later rounds do not depend on this weekend's inputs, so only the first is redone.
    with ThreadPoolExecutor(4) as pool:
        weekends = list(
            pool.map(
                lambda t: get_weekend(
                    key, rounds[t], t, s.n_sims, s.seed, overrides if t == 0 else None,
                    override_tag(overrides) if t == 0 else "",
                ),
                range(len(rounds)),
            )
        )  # fmt: skip
    return engine.outlook(round_, weekends, s)


def override_tag(o: Overrides) -> str:
    return repr((o.rain_prob, o.safety_car_prob, sorted(o.grid_penalties.items()), sorted(o.short_run_pct.items()),
                 sorted(o.long_run_pct.items()), o.practice_weight, sorted(o.inactive)))  # fmt: skip


def inputs_tag(key: str, team: TeamState, s: Settings, o: Overrides, extra: object = "") -> str:
    return repr((key, dump_state(team), s, override_tag(o), extra))


# ------------------------------------------------------------------------------ pages


def sidebar(data: Dataset, team: TeamState | None) -> Settings:
    with st.sidebar:
        st.title("F1 Fantasy engine")
        if team:
            race = data.calendar.set_index("round").loc[team.round]
            st.markdown(f"**Round {team.round}: {race['name']}**")
            st.caption(f"{race['race_date']} · {'Sprint weekend' if race['is_sprint'] else 'Standard weekend'}")
        if data.is_mock:
            st.warning("Synthetic data. Prices, pace and past scores are invented until you add your own.")
        st.subheader("Settings")
        horizon = st.slider("Plan ahead (rounds)", 1, 6, 4, help="Longer is slower, and later rounds are less certain.")
        max_k = st.slider("Most transfers to consider", 1, 7, 4)
        risk = st.slider(
            "Caution", 0.0, 1.0, 0.0, 0.05,
            help="0 plays for the average. Higher docks assets whose bad weekends are very bad.",
        )  # fmt: skip
        price_weight = st.slider(
            "Weight on budget growth", 0.0, 2.0, 1.0, 0.1,
            help="0 plays for points alone. 1 values each extra $M at what it should buy you later.",
        )  # fmt: skip
        sims = st.select_slider(
            "Simulations per round", sorted({1_000, 5_000, 10_000, 20_000, 50_000, DEFAULT_SIMS}), DEFAULT_SIMS
        )
    return Settings(n_sims=sims, horizon=horizon, max_transfers=max_k, risk_aversion=risk, price_weight=price_weight)


def page_team(data: Dataset, store: TeamStore, team: TeamState | None) -> None:
    engine_rules = get_engine(data_key()).rules
    if team is None:
        st.info(
            "No team saved yet. Enter yours below, load the demo team to look around, or let the optimizer pick one for the first race."
        )
        a, b, _ = st.columns([1, 1, 2])
        if a.button("Load demo team", type="primary", width="stretch"):
            store.save(parse_state((MOCK_DIR / "team.json").read_text()))
            st.rerun()
        if b.button("Pick my first team", width="stretch"):
            store.save(
                TeamState(2027, int(data.calendar["round"].min()), (), engine_rules.cost_cap, 0, first_race=True)
            )
            st.rerun()
    elif not team.holdings:
        st.info(
            f"Empty team with ${team.bank:.0f}M to spend. Work out transfers to get a line-up, or enter your own below."
        )
    else:
        prices = get_engine(data_key()).prices(team)
        gone = [a for a in team.lineup if a not in data.assets]
        if gone:
            st.warning(f"No longer on sale, so you need a replacement: {', '.join(gone)}")
        a, b, c, d = st.columns(4)
        a.metric(
            "Sells for", f"${team.sell_value(prices):.1f}M", f"{sum(team.profit(prices).values()):+.1f} since bought"
        )
        b.metric("Bank", f"${team.bank:.1f}M")
        c.metric("Budget", f"${team.budget(prices):.1f}M")
        d.metric("Free transfers", "Unlimited" if team.first_race else team.free_transfers)
        st.dataframe(
            logic.team_table(data, team, prices),
            hide_index=True,
            column_config=dict.fromkeys(("Purchase $M", "Sells for $M"), ONE) | {"Profit $M": SIGNED},
        )
        used = ", ".join(CHIP_NAMES[c] + (f" (round {r})" if r else "") for c, r in team.chips_used.items())
        st.caption(f"Chips used: {used or 'none'}")

    with st.expander("Edit team by hand", expanded=team is None):
        rounds = data.calendar["round"].tolist()
        round_ = st.selectbox("Picking for round", rounds, rounds.index(team.round) if team else 0)
        prices = data.prices_for(round_)
        drivers, cons = data.drivers["driver_id"].tolist(), data.constructors["constructor_id"].tolist()

        def label(a: str) -> str:
            return f"{data.names[a]} (${prices[a]:.1f}M)"

        held = team.lineup if team else ()
        rules = engine_rules
        pick_d = st.multiselect(
            "Drivers (5)", drivers, [a for a in held if a in drivers], format_func=label, max_selections=rules.n_drivers
        )
        pick_c = st.multiselect(
            "Constructors (2)",
            cons,
            [a for a in held if a in cons],
            format_func=label,
            max_selections=rules.n_constructors,
        )
        left, right = st.columns(2)
        first = left.checkbox(
            "My first race with this team (unlimited transfers)", team.first_race if team else round_ == 1
        )
        free = left.number_input(
            "Free transfers",
            0,
            rules.max_free_transfers,
            team.free_transfers if team else rules.free_transfers,
            disabled=first,
        )
        cost = sum(prices[a] for a in (*pick_d, *pick_c))
        bank = right.number_input(
            "Bank ($M)", 0.0, 100.0, float(team.bank) if team else max(0.0, round(rules.cost_cap - cost, 1)), 0.1, format="%.1f",
            help="What the game shows as remaining budget, after buying this team.",
        )  # fmt: skip
        chips = right.multiselect(
            "Chips already used", CHIPS, list(team.chips_used) if team else [], format_func=CHIP_NAMES.get
        )
        known = {h.asset_id: h for h in team.holdings} if team else {}
        bought = pd.DataFrame(
            [
                {
                    "Asset": a,
                    "Purchase $M": known[a].purchase_price if a in known else prices[a],
                    "Bought in round": known[a].purchase_round if a in known else round_,
                }
                for a in (*pick_d, *pick_c)
            ]
        )
        if len(bought):
            st.caption("Purchase prices only affect the profit shown. The game sells at today's price.")
            bought = st.data_editor(bought, hide_index=True, disabled=["Asset"], key=f"bought_{round_}_{len(bought)}")
        if st.button("Save team"):
            try:
                check_lineup(rules, (*pick_d, *pick_c), drivers)
                store.save(
                    TeamState(
                        season=2027,
                        round=int(round_),
                        holdings=tuple(
                            Holding(r["Asset"], float(r["Purchase $M"]), int(r["Bought in round"]))
                            for r in bought.to_dict("records")
                        ),
                        bank=round(float(bank), 1),
                        free_transfers=int(free),
                        first_race=first,
                        chips_used={c: (team.chips_used.get(c, 0) if team else 0) for c in chips},
                    )
                )
            except StateError as exc:
                st.error(str(exc))
            else:
                st.rerun()

    with st.expander("Prices"):
        if data.is_mock:
            st.write("Start a season folder to use real prices. It begins as a copy of the synthetic files.")
            if st.button("Start data/season"):
                init()
                st.rerun()
        else:
            st.write(
                "Upload a price list with the columns `round, asset_id, price` and, once a round is over, `points`."
            )
            upload = st.file_uploader("Weekly price list (CSV)", type="csv")
            if upload and st.button("Import prices"):
                tmp = SEASON_DIR / "_upload.csv"
                tmp.write_bytes(upload.getvalue())
                try:
                    import_prices(tmp)
                    st.rerun()
                except (SchemaError, pd.errors.ParserError) as exc:
                    st.error(str(exc))
                finally:
                    tmp.unlink()
        template = data.prices[data.prices["round"] == data.prices["round"].max()]
        st.download_button("Download the latest price list", template.to_csv(index=False), "prices.csv", "text/csv")

    with st.expander("Backup"):
        if team:
            st.download_button("Download team (JSON)", dump_state(team), "team.json", "application/json")
        restore = st.file_uploader("Restore a team (JSON)", type="json")
        if restore and st.button("Restore"):
            try:
                store.save(parse_state(restore.getvalue().decode()))
                st.rerun()
            except (ValueError, KeyError, TypeError):
                st.error("That file is not a team backup")


def page_weekend(data: Dataset, round_: int) -> Overrides:
    """The inputs live in session state so every page can use them."""
    race = data.calendar.set_index("round").loc[round_]
    key = f"weekend_{round_}"
    if key not in st.session_state:
        st.session_state[key] = logic.blank_weekend(data)
        st.session_state[f"{key}_v"] = 0
    left, mid, right = st.columns(3)
    rain = left.slider(
        "Chance of a wet race", 0, 100, int(round(100 * race["rain_prob"])), format="%d%%", key=f"rain_{round_}"
    )
    sc = mid.slider(
        "Chance of a safety car", 0, 100, int(round(100 * race["safety_car_prob"])), format="%d%%", key=f"sc_{round_}"
    )
    trust = right.slider(
        "Trust in practice pace", 0, 100, 50, format="%d%%", key=f"trust_{round_}",
        help="How far the pace columns below pull a driver away from season form.",
    )  # fmt: skip
    st.write(
        "Grid drop is in places. Pace is the gap to the quickest car, in seconds; leave blank to use season form."
        + (" On a Sprint weekend, grid penalties apply to the Grand Prix, not the Sprint." if race["is_sprint"] else "")
    )
    lap_s = st.number_input("Quickest lap of the session (s)", 50.0, 150.0, 90.0, 0.1, key=f"lap_{round_}")
    if (SEASON_DIR / "practice.csv").exists() and st.button("Use data/season/practice.csv"):
        practice = pd.read_csv(SEASON_DIR / "practice.csv")
        st.session_state[key] = logic.with_practice(st.session_state[key], practice, lap_s)
        st.session_state[f"{key}_v"] += 1
    with st.expander("Fetch practice pace from OpenF1"):
        a, b, c = st.columns([1, 2, 2])
        year = a.number_input("Season", 2023, 2027, 2027)
        place = b.text_input("Location", race["circuit"])
        session = c.selectbox("Session", ["Practice 1", "Practice 2", "Practice 3", "Sprint Qualifying"], 1)
        if st.button("Fetch"):
            from data.practice import load_practice

            try:
                with st.spinner("Fetching laps"):
                    practice = load_practice(int(year), place, session)
                st.session_state[key] = logic.with_practice(st.session_state[key], practice, lap_s)
                st.session_state[f"{key}_v"] += 1
            except (FetchError, KeyError) as exc:
                st.error(str(exc))
    names = logic.WEEKEND_COLUMNS
    edited = st.data_editor(
        st.session_state[key],
        hide_index=True,
        disabled=[names["driver"]],
        height=(len(data.drivers) + 1) * 35 + 3,
        key=f"{key}_editor_{st.session_state[f'{key}_v']}",
        column_config={
            names["drop"]: st.column_config.NumberColumn(min_value=0, max_value=21, step=1),
            names["short"]: st.column_config.NumberColumn(min_value=0.0, max_value=20.0, format="%.3f"),
            names["long"]: st.column_config.NumberColumn(min_value=0.0, max_value=20.0, format="%.3f"),
        },
    )
    if st.button("Clear this weekend's inputs"):
        st.session_state[key] = logic.blank_weekend(data)
        st.session_state[f"{key}_v"] += 1
        st.rerun()
    return logic.read_weekend(edited, rain=rain / 100, safety_car=sc / 100, lap_s=lap_s, practice_weight=trust / 100)


def page_transfers(data: Dataset, store: TeamStore, team: TeamState, s: Settings, o: Overrides) -> None:
    key = data_key()
    engine = get_engine(key)
    if data.price_round(team.round) < team.round:
        st.warning(
            f"The latest prices are for round {data.price_round(team.round)}. Import round {team.round}'s list first."
        )
    c1, c2 = st.columns(2)
    locked = tuple(c1.multiselect("Must have", data.assets, format_func=data.names.get))
    banned = tuple(c2.multiselect("Do not pick", data.assets, format_func=data.names.get))
    schedule = current_schedule(team)
    tag = inputs_tag(key, team, s, o, (locked, banned, schedule is not None))
    if st.button("Work out transfers", type="primary"):
        try:
            with st.spinner(f"Simulating {s.n_sims:,} weekends a round, then solving. About 20 seconds."):
                outlook = get_outlook(key, team.round, s, o)
                rec = engine.recommend(outlook, team, s, schedule=schedule, locked=locked, banned=banned)
            st.session_state["rec"] = (tag, rec)
        except (Infeasible, ValueError) as exc:
            st.error(str(exc))
    if "rec" not in st.session_state or st.session_state["rec"][1].best.plan.weeks[0].round != team.round:
        st.info("Set this weekend's inputs if you have any, then work out transfers.")
        return
    old, rec = st.session_state["rec"]
    if old != tag:
        st.warning("Inputs have changed since this was worked out. Work it out again to use them.")

    best = rec.best
    if best.n_transfers == 0:
        st.subheader("Hold")
    elif best.is_new_team:
        st.subheader(f"New team: {', '.join(best.buys)}")
    else:
        st.subheader(f"{best.label}: {', '.join(best.sells)} out, {', '.join(best.buys)} in")
    if best.is_new_team:  # nothing to compare it with
        a, b, c, d = st.columns(4)
        a.metric("xP this round", f"{best.xp_now:.0f}")
        b.metric(f"xP over {len(best.plan.weeks)} rounds", f"{best.xp_horizon:.0f}")
        c.metric("2x Boost", best.boost)
        d.metric("Bank", f"${best.bank_after:.1f}M")
    else:
        a, b, c, d = st.columns(4)
        a.metric("ΔxP this round", f"{best.delta_xp_now:+.1f}", help="After any hit, against making no transfers")
        b.metric(f"ΔxP over {len(best.plan.weeks)} rounds", f"{best.delta_xp_horizon:+.1f}")
        c.metric("Hit cost", f"-{best.hit_cost}" if best.hit_cost else "0")
        d.metric("Expected Δbudget", f"{'-' if best.delta_budget < -0.05 else '+'}${abs(best.delta_budget):.1f}M")
        st.dataframe(
            logic.plans_table(rec),
            hide_index=True,
            column_config=dict.fromkeys(("ΔxP now", f"ΔxP {len(best.plan.weeks)} rounds", "Value"), SIGNED)
            | {
                "Δbudget": st.column_config.NumberColumn(
                    format="%+.1f", help="Expected team value plus bank at the end of the horizon, $M"
                ),
                "Bank": st.column_config.NumberColumn(format="%.1f", help="Left after these transfers, $M"),
                "Beats hold": PERCENT,
            },
        )
        st.caption(
            f"Ranked by value: points over the horizon, later rounds counted a little less, plus budget growth at "
            f"{rec.budget_value:.1f} points per $M for the rounds after it. Every gain is against holding."
        )
    if rec.hit:
        (st.success if rec.hit.justified else st.info)(rec.hit.text)

    if rec.chips:
        st.subheader("Chips this round")
        planned = any(c.best_later_round for c in rec.chips)
        st.dataframe(
            logic.chips_now_table(rec, planned),
            hide_index=True,
            width="stretch" if planned else "content",
            column_config={"Gain now": SIGNED, "Best later": SIGNED},
        )
        if not planned:
            st.caption(
                "Points over the horizon against the best plan above. Plan the season to see whether a later round is better."
            )
    commit_form(data, store, team, rec, engine, s, o)


def commit_form(
    data: Dataset, store: TeamStore, team: TeamState, rec, engine: Engine, s: Settings, o: Overrides
) -> None:
    st.subheader("Commit")
    st.write(
        "Record what you did in the game. This moves the saved team on to the next round; you can undo it on the History page."
    )
    options = {p.label: (p.plan.weeks[0], None) for p in rec.plans}
    options |= {f"Play {CHIP_NAMES[c.chip]}": (c.plan.weeks[0], c.chip) for c in rec.chips}
    choice = st.selectbox("Start from", list(options))
    week, planned_chip = options[choice]
    drivers = data.drivers["driver_id"].tolist()
    start = week.scoring_lineup if planned_chip == LIMITLESS else week.lineup
    k = f"{team.round}_{choice}"
    lineup = st.multiselect("Team for this round", data.assets, start, format_func=data.names.get, key=f"line_{k}")
    mine = [a for a in lineup if a in drivers]
    a, b, c = st.columns(3)
    chips = [None, *team.chips_left(CHIPS)]
    chip = a.selectbox(
        "Chip", chips, chips.index(planned_chip) if planned_chip in chips else 0,
        format_func=lambda x: CHIP_NAMES[x] if x else "None", key=f"chip_{k}",
    )  # fmt: skip
    boost = b.selectbox(
        "2x Boost",
        mine,
        mine.index(week.boost) if week.boost in mine else 0,
        format_func=data.names.get,
        key=f"boost_{k}",
    )
    triple = swap = None
    if chip == TRIPLE:
        rest = [d for d in mine if d != boost]
        triple = c.selectbox(
            "3x Boost", rest, rest.index(week.triple) if week.triple in rest else 0, format_func=data.names.get
        )
    if chip == FINAL_FIX:
        if "fix_pick" in st.session_state:  # the best swap just worked out
            st.session_state["fix_out"], st.session_state["fix_in"] = st.session_state.pop("fix_pick")
        others = [d for d in drivers if d not in lineup]
        for name, choices in (("fix_out", mine), ("fix_in", others)):
            if st.session_state.get(name) not in choices:
                st.session_state.pop(name, None)
        swap = (
            c.selectbox("Final Fix out", mine, format_func=data.names.get, key="fix_out"),
            c.selectbox("Final Fix in", others, format_func=data.names.get, key="fix_in"),
        )
        final_fix_form(data, team, engine, tuple(lineup), boost, s, o)
    prices = engine.prices(team)
    expected = (
        week.expected_points if set(lineup) == set(start) and boost == week.boost and chip == planned_chip else None
    )
    args = dict(boost=boost, chip=chip, triple=triple, final_fix=swap, expected_points=expected)
    try:
        after, entry = apply_transfers(engine.rules, team, lineup, prices, drivers, **args)
    except StateError as exc:
        st.error(str(exc))
        return
    cost = entry.hits * engine.rules.transfer_penalty
    st.write(
        f"{entry.transfers} transfers, {'-' + str(cost) if cost else 'no'} hit, ${after.bank:.1f}M left in the bank, "
        f"{after.free_transfers} free transfers next round."
    )
    if team.round >= int(data.calendar["round"].max()):
        st.caption("This is the last round.")
    if st.button("Commit this team"):
        store.commit(engine.rules, lineup, prices, drivers, **args)
        st.session_state.pop("rec", None)
        st.session_state.pop("season", None)
        st.rerun()


def final_fix_form(
    data: Dataset, team: TeamState, engine: Engine, lineup: tuple[str, ...], boost: str, s: Settings, o: Overrides
) -> None:
    """Final Fix is played after qualifying, so it is decided on the real grid."""
    key = f"grid_{team.round}"
    st.write("Final Fix is played between qualifying and the Grand Prix. Once the grid is known, compare the swaps.")
    if st.button("Fetch the grid from OpenF1"):
        try:
            date = str(data.calendar.set_index("round")["race_date"][team.round])
            slots, gaps = qualifying(OpenF1Client(), team.season, date)
            st.session_state[key] = ", ".join(sorted(slots, key=lambda d: slots[d]))
            st.session_state[f"{key}_gaps"] = gaps
        except FetchError as exc:
            st.error(str(exc))
    text = st.text_area("Starting grid, first to last", key=key, placeholder="VER, NOR, LEC, ...")
    if st.button("Compare swaps"):
        verdict = compare_swaps(data, team, engine, lineup, boost, text, s, o)
        if verdict:
            st.session_state["fix"] = ((team.round, lineup, boost, text), verdict)
            if verdict.swaps:
                st.session_state["fix_pick"] = (verdict.swaps[0].out, verdict.swaps[0].into)
            st.rerun()
    asked, verdict = st.session_state.get("fix", (None, None))
    if verdict is None or asked != (team.round, lineup, boost, text):
        return
    (st.success if verdict.play else st.info)(verdict.text)
    st.dataframe(
        logic.swaps_table(verdict),
        hide_index=True,
        width="content",
        column_config={"Gain": SIGNED, "Better": PERCENT, "Bank": ONE},
    )


def compare_swaps(
    data: Dataset, team: TeamState, engine: Engine, lineup: tuple[str, ...], boost: str, text: str,
    s: Settings, o: Overrides,
) -> FinalFix | None:  # fmt: skip
    key = f"grid_{team.round}"
    prices = engine.prices(team)
    spent = sum(prices[a] for a in lineup)
    locked = replace(
        team,
        holdings=tuple(Holding(a, prices[a], team.round) for a in lineup),
        bank=round(team.budget(prices) - spent if team.lineup else team.bank - spent, 1),
    )
    gaps = st.session_state.get(f"{key}_gaps", {})
    try:
        with st.spinner("Simulating the race from this grid, and the rounds after it"):
            grid = logic.read_grid(text, data.drivers["driver_id"].tolist())
            return engine.final_fix(locked, boost, replace(o, known_grid=grid, quali_gap_pct=gaps), s)
    except ValueError as exc:
        st.error(str(exc))
        return None


def page_forecast(data: Dataset, team: TeamState | None, round_: int, s: Settings, o: Overrides) -> None:
    key = data_key()
    engine = get_engine(key)
    with st.spinner("Simulating the weekend"):
        weekend = get_weekend(key, round_, 0, s.n_sims, s.seed, o, override_tag(o))
        outlook = engine.outlook(round_, [weekend], s)
    table = logic.forecast_table(data, engine.rules, outlook, weekend, team)
    st.caption(f"{s.n_sims:,} simulated weekends. Dot: average points. Line: the middle 80% of weekends.")
    for kind, title in (("driver", "Drivers"), ("constructor", "Constructors")):
        st.subheader(title)
        part = table[table["Kind"] == kind]
        st.altair_chart(range_chart(part), width="stretch")
    st.subheader("All numbers")
    st.dataframe(
        table.drop(columns="Kind").sort_values("xP", ascending=False),
        hide_index=True,
        height=460,
        column_config=dict.fromkeys(
            ("Price $M", "xP", "Variance", "SD", "P10", "P90", "Worst 10% avg", "Points for a rise"), ONE
        )
        | {"xP per $M": st.column_config.NumberColumn(format="%.2f")}
        | {"Expected price change $M": st.column_config.NumberColumn(format="%+.2f")}
        | dict.fromkeys(("Below zero", "DNF", "Chance of a rise"), PERCENT),
    )


def range_chart(table: pd.DataFrame) -> alt.LayerChart:
    order = table.sort_values("xP", ascending=False)["Name"].tolist()
    tips = [
        alt.Tooltip("Name:N"),
        alt.Tooltip("xP:Q", format=".1f"),
        alt.Tooltip("P10:Q", title="10% of weekends below", format=".0f"),
        alt.Tooltip("P90:Q", title="10% of weekends above", format=".0f"),
        alt.Tooltip("Worst 10% avg:Q", format=".1f"),
        alt.Tooltip("Price $M:Q", format=".1f"),
    ]
    base = alt.Chart(table).encode(
        y=alt.Y(
            "Name:N",
            sort=order,
            title=None,
            axis=alt.Axis(labelLimit=180, labelOverlap=False, ticks=False, domain=False),
        ),
        tooltip=tips,
    )
    blue = "#338ced" if is_dark() else "#257de0"  # the primary colours in .streamlit/config.toml
    # A wide invisible bar makes the whole row a hover target.
    hit = base.mark_bar(opacity=0.001, size=22).encode(
        x=alt.X("P10:Q", title="Points", axis=alt.Axis(tickCount=10)), x2="P90:Q"
    )
    line = base.mark_rule(strokeWidth=2, opacity=0.45, color=blue).encode(x="P10:Q", x2="P90:Q")
    dot = base.mark_circle(size=90, opacity=1, color=blue).encode(x="xP:Q")
    return (hit + line + dot).properties(height=alt.Step(24)).configure_view(strokeWidth=0)


def is_dark() -> bool:
    return getattr(st.context.theme, "type", "light") == "dark"


def current_schedule(team: TeamState) -> ChipSchedule | None:
    saved = st.session_state.get("season")
    return saved[1] if saved and saved[2] == dump_state(team) else None


def page_season(data: Dataset, team: TeamState, s: Settings, o: Overrides) -> None:
    key = data_key()
    engine = get_engine(key)
    if st.button("Plan the season", type="primary"):
        bar = st.progress(0.0, "Simulating every remaining round")
        try:
            outlook = get_outlook(key, team.round, s, o)
            schedule = engine.chip_schedule(
                outlook, team, progress=lambda f: bar.progress(min(f, 1.0), "Solving round by round")
            )
            st.session_state["season"] = (inputs_tag(key, team, s, o), schedule, dump_state(team))
        except (Infeasible, ValueError) as exc:
            st.error(str(exc))
        bar.empty()
    schedule = current_schedule(team)
    if schedule is None:
        st.info("Works out the best round for each chip you have left. Takes about a minute.")
        return
    if st.session_state["season"][0] != inputs_tag(key, team, s, o):
        st.warning("Inputs have changed since this was worked out. Plan the season again to use them.")
    a, b, c = st.columns(3)
    a.metric("Season xP from here", f"{schedule.with_chips.expected_points:,.0f}")
    b.metric("Of which chips add", f"{schedule.total_gain:+.0f}")
    c.metric("Expected final budget", f"${schedule.with_chips.terminal_budget:.1f}M")
    if schedule.gain:
        st.subheader("What each chip adds in each round")
        st.altair_chart(chip_chart(logic.chip_table(schedule, data)), width="stretch")
        st.caption("Points over not playing it. An outlined cell is the round the plan uses. One chip a round.")
    st.subheader("Season path")
    st.dataframe(
        logic.path_table(schedule, data),
        hide_index=True,
        height=460,
        column_config={"xP": st.column_config.NumberColumn(format="%.0f"), "Budget $M": ONE}
        | {c: st.column_config.TextColumn(width="medium") for c in ("In", "Out")},
    )


def chip_chart(table: pd.DataFrame) -> alt.LayerChart:
    dark = is_dark()
    order = table.drop_duplicates("Round").sort_values("Round")["Race"].tolist()
    # One hue, from the surface up. Text flips to stay readable on the dark end.
    ramp = ["#1b2430", "#2272cc"] if dark else ["#eef4fc", "#1a5fb0"]
    top = max(1.0, float(table["Points gained"].max()))
    ink = "#efefef" if dark else "#191919"
    base = alt.Chart(table).encode(
        x=alt.X(
            "Race:N",
            sort=order,
            title=None,
            axis=alt.Axis(labelAngle=-50, labelLimit=170, labelOverlap=False, ticks=False, domain=False),
        ),
        y=alt.Y("Chip:N", title=None, axis=alt.Axis(ticks=False, domain=False)),
        tooltip=["Chip:N", "Race:N", alt.Tooltip("Points gained:Q", format="+.1f"), "Planned:N"],
    )
    cells = base.mark_rect(cornerRadius=3).encode(
        color=alt.Color(
            "Points gained:Q",
            scale=alt.Scale(range=ramp, domain=[0, top], clamp=True),
            legend=alt.Legend(title="Points", format=".0f"),
        ),
    )
    chosen = base.transform_filter("datum.Planned").mark_rect(cornerRadius=3, filled=False, stroke=ink, strokeWidth=2.5)
    text = base.mark_text(fontSize=11).encode(
        text=alt.Text("Points gained:Q", format=".0f"),
        color=alt.condition(alt.datum["Points gained"] > 0.55 * top, alt.value("#ffffff"), alt.value(ink)),
    )
    return (
        (cells + chosen + text)
        .properties(height=300)
        .configure_view(strokeWidth=0)
        .configure_scale(bandPaddingInner=0.06)
    )


def page_history(store: TeamStore) -> None:
    history = store.history()
    if not history:
        st.info("Nothing committed yet.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Round": h.round,
                    "In": ", ".join(h.buys),
                    "Out": ", ".join(h.sells),
                    "Chip": CHIP_NAMES.get(h.chip or "", ""),
                    "2x Boost": h.boost,
                    "3x Boost": h.triple or "",
                    "Transfers": h.transfers,
                    "Hits": h.hits,
                    "Bank $M": h.bank_after,
                    "Expected": h.expected_points,
                    "Actual": h.actual_points,
                }
                for h in history
            ]
        ),
        hide_index=True,
        column_config={"Bank $M": ONE, "Expected": ONE, "Actual": ONE},
    )
    a, b = st.columns(2)
    with a.form("points"):
        round_ = st.selectbox("Round", [h.round for h in reversed(history)])
        points = st.number_input("Points you scored, after hits", -500.0, 1500.0, 0.0, 1.0)
        if st.form_submit_button("Save score"):
            store.record_points(int(round_), points)
            st.rerun()
    if b.button(f"Undo round {history[-1].round}"):
        store.undo()
        st.session_state.pop("rec", None)
        st.session_state.pop("season", None)
        st.rerun()


# ------------------------------------------------------------------------------- main


def main() -> None:
    try:
        data = get_engine(data_key()).data
    except SchemaError as exc:
        st.error(f"The season files do not add up. {exc}")
        return
    store = TeamStore(DB_PATH)
    team = store.load()
    finished = team is not None and team.round > int(data.calendar["round"].max())
    settings = sidebar(data, None if finished else team)
    tabs = st.tabs(["My team", "This weekend", "Transfers", "Points forecast", "Season and chips", "History"])
    with tabs[5]:
        page_history(store)
    if finished:
        for tab in tabs[:5]:
            tab.info("The season is over. The History page has your results.")
        return
    round_ = team.round if team else int(data.calendar["round"].min())
    with tabs[0]:
        page_team(data, store, team)
    with tabs[1]:
        overrides = page_weekend(data, round_)
    with tabs[3]:
        page_forecast(data, team, round_, settings, overrides)
    # Season before Transfers: a fresh chip plan then feeds the same run's recommendation.
    for tab, page in ((tabs[4], lambda: page_season(data, team, settings, overrides)),
                      (tabs[2], lambda: page_transfers(data, store, team, settings, overrides))):  # fmt: skip
        with tab:
            if team is None:
                st.info("Set up your team on the My team page first.")
            elif not team.lineup and not team.first_race:
                st.info("Add your five drivers and two constructors on the My team page.")
            else:
                page()


main()
