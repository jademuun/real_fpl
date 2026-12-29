"""Free hit teams for each gameweek of the window (read-only), main and differential.

The pure ILP and value are in `transform/freehit.py`; the shared squad loader is
`transfers.load_squad`. The DB is opened read-only, as in `transfers`.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from .config import load_advice
from .transfers import NoData, REFRESHING, _connect, load_squad
from .transform import freehit as fh
from .transform import transfers as t

__all__ = ["NoData", "load_and_solve", "solve"]


def load_and_solve(gw: int | None = None, dsn=None, now: datetime | None = None) -> dict[str, Any]:
    """Plain dict for the CLI (and 012d later). `gw` must be in the window, else ValueError."""
    conn = _connect(dsn)
    try:
        try:
            L = load_squad(conn, now or datetime.now(timezone.utc))
        except REFRESHING as exc:
            raise NoData(f"data refreshing or table missing: {exc}") from None
    finally:
        conn.close()
    return _solve(L, gw)


def solve(conn, now: datetime | None = None) -> dict[str, Any]:
    """For the web page: solve on the caller's (request, read-only) connection.

    Always all three gameweeks; the page picks one itself. Unlike `load_and_solve` this does
    not turn REFRESHING errors into NoData: the app's `data_refreshing` handler shows its
    503 page for them, as on every other page.
    """
    return _solve(load_squad(conn, now or datetime.now(timezone.utc)), None)


def _solve(L: dict[str, Any], gw: int | None) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = load_advice()["free_hit"]
    bench = dict(cfg["bench"])
    cap = dict(cfg["differential"])
    d, squad, info, points, p_play = L["d"], L["squad"], L["info"], L["points"], L["p_play"]
    positions, clubs = L["positions"], L["clubs"]
    in_squad = set(squad)
    window = [d, d + 1, d + 2]
    if gw is not None and gw not in window:
        raise ValueError(f"--gw {gw} is outside the window GW{window[0]}-GW{window[-1]}")

    # Pool: 012b's buy pool plus a club, plus the whole current squad (so it is always feasible).
    codes = [c for c in points if c in info and info[c]["position"] in t.POSITIONS
             and info[c]["club_id"] is not None]
    codes += [c for c in squad if c not in points or info[c]["club_id"] is None]
    zero = [0.0] * 3
    # What he costs in a free hit: keeping a squad player is not a sale.
    cost = {c: L["sell"][c] if c in in_squad else info[c]["now_cost"] for c in codes}
    budget = L["bank"] + sum(L["sell"][c] for c in squad)

    out_gws, teams = [], {}
    for k, g in enumerate(window):
        pts = {c: points.get(c, zero)[k] for c in codes}
        pp = {c: p_play.get(c, [1.0] * 3)[k] for c in codes}
        pool = {c: {"position": positions[c], "club": clubs[c] if c in codes else None,
                    "cost": cost[c], "pts": pts[c], "owned": info[c]["selected_by_percent"]}
                for c in codes}
        cur = fh.value(squad, positions, pts, pp)
        # The solver's objective on the current 15 alone (same XI/captain/first-sub choice):
        # the main team must reach at least this, since the 15 are in the pool and fit the budget.
        cur_obj = fh.solve({c: pool[c] for c in squad}, sum(cost[c] for c in squad), bench)
        row = {"gw": g, "current": cur["value"], "chip": fh.chip_note(L["freehit_gws"], g),
               "current_objective": cur_obj["objective"] if cur_obj else None}
        for name, c in (("main", None), ("diff", cap)):
            sol = fh.solve(pool, budget, bench, c)
            row[name] = None
            if sol is not None:
                v = fh.value(sol["squad"], positions, pts, pp)
                row[name] = {"value": v["value"], "gain": v["value"] - cur["value"],
                             "objective": sol["objective"], "solver_xi": sol["xi"],
                             "players": _players(v, pool, info, in_squad)}
        row["diff_cost"] = (row["main"]["value"] - row["diff"]["value"]
                            if row["main"] and row["diff"] else None)
        out_gws.append(row)

    best = max((r for r in out_gws if r["main"]), key=lambda r: r["main"]["gain"], default=None)
    return {
        "model_version": L["pred"]["model_version"], "decision_gw": d, "budget": budget,
        "bench": bench, "differential": cap, "window": window,
        "freehit_gws": sorted(L["freehit_gws"]), "gameweeks": out_gws,
        "show_gw": gw if gw is not None else (best["gw"] if best else None),
        "elapsed": time.perf_counter() - t0,
    }


def _players(v: dict, pool: dict, info: dict, in_squad: set[str]) -> list[dict[str, Any]]:
    """The printed team: XI (as gw_value picks it), then the bench best first."""
    cap = v["captain"]
    rows = []
    for bench, ids in ((False, v["xi_ids"]), (True, v["bench_ids"])):
        for c in ids:
            rows.append({
                "opta_code": c, "position": pool[c]["position"], "name": info[c]["name"],
                "club": info[c]["club"], "cost": pool[c]["cost"], "pts": pool[c]["pts"],
                "owned": pool[c]["owned"], "captain": c == cap, "bench": bench,
                "in_squad": c in in_squad})
    return rows
