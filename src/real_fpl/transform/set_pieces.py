"""Who takes set pieces now, and who gained or lost a role recently. Pure: rows in, dicts out.

The one place this logic lives; Risers, the player page and `real-fpl transfers` all call
`analyse` so they cannot disagree. Input is the rows of `set_piece_orders` of one season
(docs/contracts.md): one row per player per fetch, with the three orders.

A *role* is an order of 1 or 2 for one of the three kinds, written P1 (penalties), C1
(corners and indirect free kicks), F1 (direct free kicks). Order 3 and up is not shown.
A change stays visible until FPL changes that role again; "fresh" means within 3 gameweeks.
"""

from __future__ import annotations

from typing import Any, Iterable

WINDOW = 3          # a change is "fresh" (highlighted) while it began within this many gameweeks
KINDS = (("P", "penalties_order"), ("C", "corners_order"), ("F", "direct_fk_order"))

TOOLTIP = {
    "P": "penalty taker", "C": "corner and indirect free-kick taker", "F": "direct free-kick taker",
}


def role_tip(label: str) -> str:
    """Tooltip text for a label such as 'P1': what it means, and why it adds no points."""
    kind, order = label[0], label[1]
    rank = "first choice" if order == "1" else "second choice"
    return (f"{rank} {TOOLTIP[kind]} according to FPL. Already partly in the prediction: "
            "a penalty taker's xG includes his penalties.")


def _roles(row: dict[str, Any]) -> frozenset[str]:
    return frozenset(f"{k}{row[col]}" for k, col in KINDS if row.get(col) in (1, 2))


def _sort(labels: Iterable[str]) -> list[str]:
    return sorted(labels, key=lambda s: ("PCF".index(s[0]), s[1]))


def _gaps(gameweeks: list[int]) -> list[tuple[int, int]]:
    """Runs of gameweeks between two saved ones that have no fetch: [(4, 10)] = GW4-10."""
    return [(a + 1, b - 1) for a, b in zip(gameweeks, gameweeks[1:]) if b - a > 1]


def analyse(rows: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    """Current roles, changes and history per player; None when there is no usable fetch.

    Result: {"gameweek": g, "gaps": [(a, b)],
             "players": {opta_code: {"current": [labels], "since": {label: gw},
                                     "lost": {label: gw}, "fresh": [labels],
                                     "after_gap": {label: note}, "history": [(gw, [labels])]}}}
    For every role the player holds now or held in any fetch this season we find the final
    unbroken run of its current state. Held now and the run starts at the season's first fetch:
    no entry in "since" (he has had it as long as we know). Held now, run starts later:
    "since"[label] = that gameweek. Not held now but held before: "lost"[label] = the gameweek the
    absence began. A change stays until FPL changes that role again, however old.
    "fresh" = labels whose change began less than WINDOW gameweeks before the newest fetch;
    "after_gap" = labels whose run starts at the first fetch after a gap in the saved gameweeks,
    with a note (the change may have happened inside the gap). `history` has one entry per change
    of the player's confirmed roles; an empty list means he had no role then.
    """
    # Fetches with no gameweek (season over, or before the start) are ignored everywhere.
    by_fetch: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r.get("gameweek") is None:
            continue
        f = by_fetch.setdefault(r["fetched_at"], {"gameweek": r["gameweek"], "roles": {}})
        f["roles"][r["opta_code"]] = _roles(r)
    if not by_fetch:
        return None
    order = sorted(by_fetch)                       # oldest first; fetched_at sorts as time
    fetches = [by_fetch[k] for k in order]
    g = fetches[-1]["gameweek"]

    codes = {c for f in fetches for c in f["roles"]}
    none: frozenset[str] = frozenset()
    players: dict[str, dict[str, Any]] = {}
    for code in codes:
        # A player with no row in a fetch (new to the season) had no role then.
        raw = [f["roles"].get(code, none) for f in fetches]
        # FPL's list sometimes lacks whole clubs for one fetch. A state counts only when a
        # neighbouring fetch shows the same; otherwise he keeps his previous confirmed state.
        # The first fetch is taken as it is, so a real change shows one fetch late, not never.
        states = [raw[0]]
        for i in range(1, len(raw)):
            seen_twice = raw[i] == raw[i - 1] or (i + 1 < len(raw) and raw[i] == raw[i + 1])
            states.append(raw[i] if seen_twice else states[-1])
        cur = states[-1]
        history: list[tuple[int, list[str]]] = []
        prev = none
        for f, s in zip(fetches, states):
            if s != prev:
                history.append((f["gameweek"], _sort(s)))
                prev = s
        since: dict[str, int] = {}
        lost: dict[str, int] = {}
        fresh: list[str] = []
        after_gap: dict[str, str] = {}
        for label in _sort(frozenset().union(*states)):
            held = label in cur
            i = len(states) - 1                    # walk back while the state is still the same
            while i > 0 and (label in states[i - 1]) == held:
                i -= 1
            if i == 0 and held:
                continue                           # held in every fetch: a plain badge
            start = fetches[i]["gameweek"]
            (since if held else lost)[label] = start
            if start > g - WINDOW:
                fresh.append(label)
            if i > 0 and start - fetches[i - 1]["gameweek"] > 1:
                gap = gap_note([(fetches[i - 1]["gameweek"] + 1, start - 1)])
                after_gap[label] = f"First seen GW{start}; {gap}, so it may have changed earlier."
        players[code] = {"current": _sort(cur), "since": since, "lost": lost, "fresh": fresh,
                         "after_gap": after_gap, "history": history}
    return {"gameweek": g, "gaps": _gaps(sorted({f["gameweek"] for f in fetches})),
            "players": players}


def badges(info: dict[str, Any] | None) -> list[dict[str, Any]]:
    """What to draw for one player: current roles (highlighted when fresh), then lost ones.

    Each: {"label", "state": "current" | "fresh" | "lost", "since": gw or None, "tip"}.
    "since" is the gameweek of the change; None for a role held from the start of our data.
    """
    if not info:
        return []
    out = []
    for label in info["current"]:
        state = "fresh" if label in info["fresh"] else "current"
        out.append({"label": label, "state": state, "since": info["since"].get(label),
                    "tip": _tip(info, label)})
    for label in _sort(info["lost"]):
        out.append({"label": label, "state": "lost", "since": info["lost"][label],
                    "tip": _tip(info, label)})
    return out


def _tip(info: dict[str, Any], label: str) -> str:
    return " ".join(x for x in (role_tip(label), info["after_gap"].get(label, "")) if x)


def plain(info: dict[str, Any] | None) -> str:
    """The same for a terminal: 'P1' from the start, 'P1>13' since GW13, '-P1' lost, and a '*'
    after any change within WINDOW gameweeks. '' when there is nothing."""
    out = []
    for b in badges(info):
        text = ("-" if b["state"] == "lost" else "") + b["label"]
        if b["state"] != "lost" and b["since"] is not None:
            text += f">{b['since']}"
        out.append(text + ("*" if b["label"] in info["fresh"] else ""))
    return " ".join(out)


# The values of the `sp` filter on Players and Predictions -> the kinds of role they accept.
FILTERS = {"any": "PCF", "penalties": "P", "corners": "C", "free_kicks": "F"}


def has_role(info: dict[str, Any] | None, kind: str | None) -> bool:
    """True when he currently has a role (order 1 or 2) of this kind: a key of FILTERS.

    Lost roles don't count, nor does a player without info; an unknown kind matches nothing
    (callers treat an unknown filter value as "no filter" before they get here).
    """
    letters = FILTERS.get(kind or "")
    return bool(info and letters and any(label[0] in letters for label in info["current"]))


def first_choice(info: dict[str, Any] | None) -> str:
    """'P1 C1': only his first-choice roles, for places with no room (pitch cards)."""
    return " ".join(x for x in (info or {}).get("current", []) if x.endswith("1"))


def history_lines(info: dict[str, Any] | None) -> list[str]:
    """['GW11: P1, C2', 'GW14: P2'] for the player page; a lost state reads 'no role'."""
    if not info:
        return []
    return [f"GW{gw}: {', '.join(labels) if labels else 'no role'}" for gw, labels in info["history"]]


def gap_note(gaps: list[tuple[int, int]]) -> str:
    """'no saved data for GW4-10', worked out from the fetches; '' when nothing is missing."""
    if not gaps:
        return ""
    return "no saved data for " + ", ".join(
        f"GW{a}" if a == b else f"GW{a}-{b}" for a, b in gaps)
