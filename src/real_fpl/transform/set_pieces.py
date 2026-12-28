"""Who takes set pieces now, and who gained a role recently. Pure: rows in, dicts out.

The one place this logic lives; Risers, the player page and `real-fpl transfers` all call
`analyse` so they cannot disagree. Input is the rows of `set_piece_orders` of one season
(docs/contracts.md): one row per player per fetch, with the three orders.

A *role* is an order of 1 or 2 for one of the three kinds, written P1 (penalties), C1
(corners and indirect free kicks), F1 (direct free kicks). Order 3 and up is not shown.
Badges are plain; only Risers flags a recent gain ("gained set pieces").
"""

from __future__ import annotations

from typing import Any, Iterable

GAINED_WINDOW = 5   # Risers tags a role gained less than this many gameweeks before the newest fetch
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
    """Current roles, recent gains and history per player; None when there is no usable fetch.

    Result: {"gameweek": g, "gaps": [(a, b)],
             "players": {opta_code: {"current": [labels], "gained": [labels],
                                     "history": [(gw, [labels])]}}}
    "gained" = roles held now whose final unbroken run began after the season's first fetch and
    less than GAINED_WINDOW gameweeks before the newest fetch (so a role first seen right after a
    gap counts only while that gameweek is itself inside the window). A role held since the first
    fetch never counts. `history` has one entry per change of the player's confirmed roles; an
    empty list means he had no role then.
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
        gained: list[str] = []
        for label in _sort(cur):
            i = len(states) - 1                    # walk back while he still holds the role
            while i > 0 and label in states[i - 1]:
                i -= 1
            if i > 0 and fetches[i]["gameweek"] > g - GAINED_WINDOW:
                gained.append(label)
        players[code] = {"current": _sort(cur), "gained": gained, "history": history}
    return {"gameweek": g, "gaps": _gaps(sorted({f["gameweek"] for f in fetches})),
            "players": players}


def badges(info: dict[str, Any] | None) -> list[dict[str, str]]:
    """What to draw for one player: his current roles, plain. Each: {"label", "tip"}."""
    if not info:
        return []
    return [{"label": x, "tip": role_tip(x)} for x in info["current"]]


def plain(info: dict[str, Any] | None) -> str:
    """The same for a terminal: 'P1 C2'. '' when there is nothing."""
    return " ".join(b["label"] for b in badges(info))


def gained_tip(info: dict[str, Any] | None) -> str:
    """Tooltip of Risers' "gained set pieces" tag: 'now first-choice penalty taker, second-choice
    corner taker'. '' when he gained nothing recently (then no tag is drawn)."""
    if not info or not info["gained"]:
        return ""
    return "now " + ", ".join(
        f"{'first' if x[1] == '1' else 'second'}-choice {TOOLTIP[x[0]]}" for x in info["gained"])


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
