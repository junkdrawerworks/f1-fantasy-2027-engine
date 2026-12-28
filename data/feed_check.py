"""Notice when the official game's feed changes shape, before it spoils your prices.

The feed is undocumented. :func:`problems` lists what would make its numbers wrong or
unreadable; :func:`news` lists what is merely different from the 2026 feed this was written for.
"""

from __future__ import annotations

from typing import Any

#: What the parser reads. Without any of these, a price list cannot be trusted.
NEEDED = ("IsActive", "PositionName", "FUllName", "DriverTLA", "TeamName", "Value", "OldPlayerValue", "GamedayPoints", "NoNegativePoints", "SessionWisePoints")  # fmt: skip
#: The rest of what each entry held in 2026.
KNOWN = {
    *NEEDED, "PlayerId", "Skill", "TeamId", "DisplayName", "Status", "DriverReference", "CountryName",
    "OverallPpints", "SelectedPercentage", "CaptainSelectedPercentage", "BestRaceFinished", "HigestGridStart",
    "HigestChampFinish", "FastestPitstopAward", "BestRaceFinishCount", "HighestGridStartCount",
    "HighestChampFinishCount", "FastestPitstopAwardCount", "QualifyingPoints", "RacePoints", "SprintPoints",
    "F1PlayerId", "FirstName", "LastName", "AdditionalStats", "old_Value", "new_value",
    "ProjectedGamedayPoints", "ProjectedNoNegativePoints", "ProjectedOverallPpints",
}  # fmt: skip
SESSIONS = {"Qualifying", "Sprint Qualifying", "Race"}
PRICE_RANGE = (1.0, 60.0)


def entries(payload: Any) -> list[dict]:
    try:
        rows = payload["Data"]["Value"]
    except (KeyError, TypeError):
        return []
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def problems(payload: Any, constructors: dict[str, str], *, drivers: int = 22) -> list[str]:
    """Reasons not to believe this price list; empty if it looks right."""
    rows = entries(payload)
    if not rows:
        return ["there is no list of drivers and teams where it used to be (Data > Value)"]
    missing = [f for f in NEEDED if any(f not in r for r in rows)]
    if missing:
        return [f"fields are missing: {', '.join(missing)}"]
    out = []
    on_sale = [r for r in rows if str(r["IsActive"]) == "1"]
    kinds = {r["PositionName"] for r in on_sale}
    if kinds != {"DRIVER", "CONSTRUCTOR"}:
        return [f"entries are labelled {sorted(map(str, kinds))}, not DRIVER and CONSTRUCTOR"]
    people = [r for r in on_sale if r["PositionName"] == "DRIVER"]
    teams = [r for r in on_sale if r["PositionName"] == "CONSTRUCTOR"]
    if len(people) != drivers:
        out.append(f"{len(people)} drivers are on sale, expected {drivers}")
    codes = [r["DriverTLA"] for r in people]
    twice = sorted({str(c) for c in codes if codes.count(c) > 1})
    if twice:
        out.append(f"more than one driver on sale is called {', '.join(twice)}")
    strangers = sorted({str(r["FUllName"]) for r in teams} - set(constructors))
    if strangers:
        out.append(f"there are teams this repo has no id for: {', '.join(strangers)}")
    if len(teams) != len(constructors):
        out.append(f"{len(teams)} teams are on sale, expected {len(constructors)}")
    for r in on_sale:
        try:
            price = float(r["Value"])
            float(r["OldPlayerValue"]), float(r["GamedayPoints"] or 0), float(r["NoNegativePoints"] or 0)
        except (TypeError, ValueError):
            out.append(f"{r['FUllName']} has a price or score that is not a number")
            continue
        if not PRICE_RANGE[0] <= price <= PRICE_RANGE[1]:
            out.append(f"{r['FUllName']} costs {price:g}, which cannot be $M")
    return out


def news(payload: Any) -> list[str]:
    """Differences from 2026 that do no harm but may be worth using."""
    rows = entries(payload)
    seen = {k for r in rows for k in r}
    out = []
    if rows and seen - KNOWN:
        out.append(f"new fields: {', '.join(sorted(seen - KNOWN))}")
    if rows and KNOWN - seen:
        out.append(f"fields that have gone: {', '.join(sorted(KNOWN - seen))}")
    labels = {s.get("sessiontype") for r in rows for s in r.get("SessionWisePoints") or []}
    if labels - SESSIONS:
        out.append(f"new kinds of session: {', '.join(sorted(map(str, labels - SESSIONS)))}")
    return out
