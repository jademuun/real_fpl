"""Who takes set pieces now, and who gained or lost a role recently. Pure: rows in, dicts out.

The one place this logic lives; Risers, the player page and `real-fpl transfers` all call
`analyse` so they cannot disagree. Input is the rows of `set_piece_orders` of one season
(docs/contracts.md): one row per player per fetch, with the three orders.

A *role* is an order of 1 or 2 for one of the three kinds, written P1 (penalties), C1
(corners and indirect free kicks), F1 (direct free kicks). Order 3 and up is not shown.
"Recent" uses the same 3-gameweek window as Risers.
"""

from __future__ import annotations

from typing import Any, Iterable

WINDOW = 3          # compare with the newest fetch at least this many gameweeks older...
MAX_GAP = 5         # ...but not older than this, or "recent" would span many gameweeks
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
    """Current roles, recent changes and history per player; None when there is no usable fetch.

    Result: {"gameweek": g, "reference_gameweek": gw or None, "gaps": [(a, b)],
             "players": {opta_code: {"current": [labels], "new": {label: since_gw},
                                     "lost": {label: since_gw}, "history": [(gw, [labels])]}}}
    "new"/"lost" are empty when there is no reference fetch (see below). `history` has one
    entry per change of the player's roles, with the gameweek of the fetch where it first
    appeared; an empty list means he had no role then.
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
    newest = fetches[-1]
    g = newest["gameweek"]

    ref = None
    for f in reversed(fetches):
        if f["gameweek"] <= g - WINDOW:
            ref = f
            break
    if ref is not None and ref["gameweek"] < g - MAX_GAP:
        ref = None

    codes = {c for f in fetches for c in f["roles"]}
    none: frozenset[str] = frozenset()
    players: dict[str, dict[str, Any]] = {}
    for code in codes:
        # A player with no row in a fetch (new to the season) had no role then.
        states = [f["roles"].get(code, none) for f in fetches]
        cur = states[-1]
        history: list[tuple[int, list[str]]] = []
        prev = none
        for f, s in zip(fetches, states):
            if s != prev:
                history.append((f["gameweek"], _sort(s)))
                prev = s
        new: dict[str, int] = {}
        lost: dict[str, int] = {}
        if ref is not None:
            before = ref["roles"].get(code, none)
            for label, bucket, present in (
                    *((x, new, True) for x in cur - before),
                    *((x, lost, False) for x in before - cur)):
                # Walk back while the role is still in the same state as now; the run's first
                # fetch is "since". A role gained, lost and gained again counts from the last gain.
                since = fetches[-1]["gameweek"]
                for f, s in zip(reversed(fetches), reversed(states)):
                    if (label in s) != present:
                        break
                    since = f["gameweek"]
                bucket[label] = since
        players[code] = {"current": _sort(cur), "new": new, "lost": lost, "history": history}
    return {"gameweek": g, "reference_gameweek": ref["gameweek"] if ref else None,
            "gaps": _gaps(sorted({f["gameweek"] for f in fetches})), "players": players}


def badges(info: dict[str, Any] | None) -> list[dict[str, Any]]:
    """What to draw for one player: current roles (flagged when new), then lost ones.

    Each: {"label", "state": "current" | "new" | "lost", "since": gw or None, "tip"}.
    """
    if not info:
        return []
    out = []
    for label in info["current"]:
        since = info["new"].get(label)
        out.append({"label": label, "state": "new" if since is not None else "current",
                    "since": since, "tip": role_tip(label)})
    for label in _sort(info["lost"]):
        out.append({"label": label, "state": "lost", "since": info["lost"][label],
                    "tip": role_tip(label)})
    return out


def plain(info: dict[str, Any] | None) -> str:
    """The same for a terminal: 'P1* C2', a lost role as '-P1*'. '' when there is nothing."""
    return " ".join(
        {"current": b["label"], "new": b["label"] + "*", "lost": "-" + b["label"] + "*"}[b["state"]]
        for b in badges(info))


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
