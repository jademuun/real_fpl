"""Load the tracked team and the predictions (read-only), then run the transfer search.

The pure logic is in `transform/transfers.py`. The DB is opened with mode=ro, as
`llm.top_predictions` does: this task must never write it.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from .config import DB_PATH, load_config
from .transform import transfers as t
from .web import queries


class NoData(RuntimeError):
    """Something needed is missing (message is safe to print)."""


def _connect(db_path=None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    except sqlite3.OperationalError as exc:
        raise NoData(f"cannot open the database read-only: {exc}") from None
    conn.row_factory = sqlite3.Row
    return conn


def load_and_search(free: int = 1, db_path=None) -> dict[str, Any]:
    conn = _connect(db_path)
    try:
        try:
            return _run(conn, free)
        except sqlite3.OperationalError as exc:
            raise NoData(f"data refreshing or table missing: {exc}") from None
    finally:
        conn.close()


def _run(conn: sqlite3.Connection, free: int) -> dict[str, Any]:
    season = load_config()["current_season"]
    pred = queries.live_predictions(conn, season)
    if pred is None:
        raise NoData("no predictions yet")
    d = pred["decision_gw"]

    # Same entry the UI's "My team" page shows: the newest gameweek with picks.
    latest = conn.execute(
        "SELECT entry_id, MAX(gameweek) AS gw FROM entry_picks WHERE season = ? "
        "GROUP BY entry_id ORDER BY gw DESC, entry_id LIMIT 1", (season,)
    ).fetchone()
    if latest is None:
        raise NoData("no team yet")
    entry, gw = latest["entry_id"], latest["gw"]

    chips = {r["gameweek"]: r["active_chip"] for r in conn.execute(
        "SELECT gameweek, active_chip FROM entry_gw WHERE season = ? AND entry_id = ?",
        (season, entry))}
    freehit_gws = {g for g, c in chips.items() if c == "freehit"}
    # After a free hit the squad reverts, so the free hit week's picks are not "my team".
    pick_gw = gw - 1 if gw in freehit_gws else gw

    pick_rows = conn.execute(
        "SELECT opta_code, fpl_element_id FROM entry_picks WHERE season = ? AND entry_id = ? "
        "AND gameweek = ? ORDER BY slot", (season, entry, pick_gw)).fetchall()
    if any(r["opta_code"] is None for r in pick_rows):
        raise NoData("a pick has no opta_code (unmapped element); cannot continue")
    picks = [r["opta_code"] for r in pick_rows]
    bank_row = conn.execute(
        "SELECT bank FROM entry_gw WHERE season = ? AND entry_id = ? AND gameweek = ?",
        (season, entry, pick_gw)).fetchone()
    transfers = [dict(r) for r in conn.execute(
        "SELECT * FROM entry_transfers WHERE season = ? AND entry_id = ?", (season, entry))]
    if any(x["opta_in"] is None or x["opta_out"] is None for x in transfers):
        raise NoData("an entry_transfers row has no opta_code (unmapped); cannot continue")

    squad, applied = t.current_squad(picks, pick_gw, transfers, freehit_gws)
    bank = t.bank_now(bank_row["bank"], applied)

    # Every player with a snapshot this season, from HIS OWN latest row (the season's
    # global latest snapshot may lack him). Names and clubs as the UI joins them.
    info = {}
    for r in conn.execute(
        """
        SELECT s.opta_code, s.now_cost, s.cost_change_start, s.status,
               COALESCE(p.web_name, s.opta_code) AS name,
               COALESCE(sp.position, p.position) AS position,
               COALESCE(sp.fpl_team_id, p.fpl_team_id) AS club_id,
               tm.short_name AS club
        FROM player_snapshots s
        JOIN (SELECT opta_code, MAX(snapshot_ts) AS ts FROM player_snapshots
              WHERE season = :season GROUP BY opta_code) m
          ON m.opta_code = s.opta_code AND m.ts = s.snapshot_ts
        LEFT JOIN players p ON p.opta_code = s.opta_code
        LEFT JOIN season_players sp ON sp.opta_code = s.opta_code AND sp.season = :season
        LEFT JOIN teams tm ON tm.season = :season
                          AND tm.fpl_team_id = COALESCE(sp.fpl_team_id, p.fpl_team_id)
        WHERE s.season = :season
        """, {"season": season}):
        info[r["opta_code"]] = dict(r)
    missing = [p for p in squad if p not in info]
    if missing:
        raise NoData(f"squad players with no snapshot: {missing}")

    points: dict[str, list[float]] = {}
    window = [d, d + 1, d + 2]
    for r in conn.execute(
        "SELECT opta_code, gameweek, SUM(pred_points) AS pts FROM predictions_gw "
        "WHERE season = ? AND decision_gw = ? AND model_version = ? AND gameweek BETWEEN ? AND ? "
        "GROUP BY opta_code, gameweek", (season, d, pred["model_version"], d, d + 2)):
        points.setdefault(r["opta_code"], [0.0, 0.0, 0.0])[r["gameweek"] - d] = r["pts"] or 0.0

    positions = {c: i["position"] for c, i in info.items()}
    clubs = {c: i["club_id"] for c, i in info.items()}
    price = {c: i["now_cost"] for c, i in info.items()}
    start = {c: i["now_cost"] - (i["cost_change_start"] or 0) for c, i in info.items()}
    paid = t.purchase_prices(squad, transfers, freehit_gws, start)
    sell = {p: t.selling_price(paid[p], price[p]) for p in squad}

    # Buy candidates: only players the model has predictions for (anyone else scores 0
    # and can never raise the team's value).
    pool = [c for c in points if c in info and info[c]["position"] in t.POSITIONS]
    cands = t.candidates(squad, pool, positions, clubs, price, sell, bank, points, free)
    per_gw = t.squad_value(squad, positions, points)

    # Who is in the best XI in each week: shown as the number of weeks (of 3).
    xi_weeks = {p: 0 for p in squad}
    for g in range(3):
        for p in _xi_members(squad, positions, points, g):
            xi_weeks[p] += 1

    rows = []
    for p in squad:
        i = info[p]
        rows.append({
            "opta_code": p, "position": i["position"], "name": i["name"], "club": i["club"],
            "now": price[p], "paid": paid[p], "sell": sell[p],
            "points": points.get(p, [0.0] * 3), "has_prediction": p in points,
            "xi_weeks": xi_weeks[p],
        })
    rows.sort(key=lambda r: (t.POSITIONS.index(r["position"]), -sum(r["points"])))

    def label(c):
        return {"opta_code": c, "name": info[c]["name"], "club": info[c]["club"],
                "position": info[c]["position"]}
    for c in cands:
        c["out"], c["in"] = label(c["out"]), label(c["in"])

    return {
        "model_version": pred["model_version"], "decision_gw": d, "pick_gw": pick_gw,
        "free": free, "squad": rows, "bank": bank, "value_per_gw": per_gw,
        "value": sum(per_gw), "no_prediction": sum(1 for r in rows if not r["has_prediction"]),
        "candidates": cands, "roll": t.roll(free), "applied_transfers": len(applied),
    }


def _xi_members(squad, positions, points, g) -> list[str]:
    """The players in the best XI for window gameweek g (same search as best_xi)."""
    zero = [0.0] * 3
    by = {pos: sorted((p for p in squad if positions[p] == pos),
                      key=lambda p: points.get(p, zero)[g], reverse=True) for pos in t.POSITIONS}
    best, pick = float("-inf"), []
    for dd in range(3, 6):
        for mm in range(2, 6):
            ff = 10 - dd - mm
            if not 1 <= ff <= 3:
                continue
            xi = by["GKP"][:1] + by["DEF"][:dd] + by["MID"][:mm] + by["FWD"][:ff]
            if len(xi) != 11:
                continue
            s = sum(points.get(p, zero)[g] for p in xi)
            if s > best:
                best, pick = s, xi
    return pick
