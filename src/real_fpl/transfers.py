"""Load the tracked team and the predictions (read-only), then run the transfer search.

The pure logic is in `transform/transfers.py`. The DB is opened with a read-only
session (db.connect(readonly=True)), as `llm.top_predictions` does: this task must never write it.
"""

from __future__ import annotations

import time
from typing import Any

import psycopg

from . import db
from .config import load_config
from .transform import transfers as t
from .web import queries, stats


class NoData(RuntimeError):
    """Something needed is missing (message is safe to print)."""


# "Data is refreshing": the table is gone mid-rebuild, or locked behind the rebuild's DROP.
REFRESHING = (psycopg.errors.UndefinedTable, psycopg.errors.LockNotAvailable)


def _connect(dsn=None) -> psycopg.Connection:
    try:
        return db.connect(dsn, readonly=True)
    except psycopg.OperationalError as exc:
        raise NoData(f"cannot open the database: {exc}") from None


def load_and_search(free: int = 1, dsn=None) -> dict[str, Any]:
    conn = _connect(dsn)
    try:
        try:
            return _run(conn, free)
        except REFRESHING as exc:
            raise NoData(f"data refreshing or table missing: {exc}") from None
    finally:
        conn.close()


def _run(conn: psycopg.Connection, free: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    season = load_config()["current_season"]
    pred = queries.live_predictions(conn, season)
    if pred is None:
        raise NoData("no predictions yet")
    d = pred["decision_gw"]

    # Same entry the UI's "My team" page shows: the newest gameweek with picks.
    latest = conn.execute(
        "SELECT entry_id, MAX(gameweek) AS gw FROM entry_picks WHERE season = %s "
        "GROUP BY entry_id ORDER BY gw DESC, entry_id LIMIT 1", (season,)
    ).fetchone()
    if latest is None:
        raise NoData("no team yet")
    entry, gw = latest["entry_id"], latest["gw"]

    chips = {r["gameweek"]: r["active_chip"] for r in conn.execute(
        "SELECT gameweek, active_chip FROM entry_gw WHERE season = %s AND entry_id = %s",
        (season, entry))}
    freehit_gws = {g for g, c in chips.items() if c == "freehit"}
    # After a free hit the squad reverts, so the free hit week's picks are not "my team".
    pick_gw = gw - 1 if gw in freehit_gws else gw

    pick_rows = conn.execute(
        "SELECT opta_code, fpl_element_id FROM entry_picks WHERE season = %s AND entry_id = %s "
        "AND gameweek = %s ORDER BY slot", (season, entry, pick_gw)).fetchall()
    if any(r["opta_code"] is None for r in pick_rows):
        raise NoData("a pick has no opta_code (unmapped element); cannot continue")
    picks = [r["opta_code"] for r in pick_rows]
    bank_row = conn.execute(
        "SELECT bank FROM entry_gw WHERE season = %s AND entry_id = %s AND gameweek = %s",
        (season, entry, pick_gw)).fetchone()
    transfers = [dict(r) for r in conn.execute(
        "SELECT * FROM entry_transfers WHERE season = %s AND entry_id = %s", (season, entry))]
    if any(x["opta_in"] is None or x["opta_out"] is None for x in transfers):
        raise NoData("an entry_transfers row has no opta_code (unmapped); cannot continue")

    squad, applied = t.current_squad(picks, pick_gw, transfers, freehit_gws)
    bank = t.bank_now(bank_row["bank"], applied)

    # Every player with a snapshot this season, from HIS OWN latest row (the season's
    # global latest snapshot may lack him). Names and clubs as the UI joins them.
    info = {}
    for r in conn.execute(
        """
        SELECT s.opta_code, s.now_cost, s.cost_change_start, s.status, s.snapshot_ts,
               s.cost_change_event, s.selected_by_percent,
               s.transfers_in_event - s.transfers_out_event AS net_transfers,
               COALESCE(p.web_name, s.opta_code) AS name,
               COALESCE(sp.position, p.position) AS position,
               COALESCE(sp.fpl_team_id, p.fpl_team_id) AS club_id,
               tm.short_name AS club
        FROM player_snapshots s
        JOIN (SELECT opta_code, MAX(snapshot_ts) AS ts FROM player_snapshots
              WHERE season = %(season)s GROUP BY opta_code) m
          ON m.opta_code = s.opta_code AND m.ts = s.snapshot_ts
        LEFT JOIN players p ON p.opta_code = s.opta_code
        LEFT JOIN season_players sp ON sp.opta_code = s.opta_code AND sp.season = %(season)s
        LEFT JOIN teams tm ON tm.season = %(season)s
                          AND tm.fpl_team_id = COALESCE(sp.fpl_team_id, p.fpl_team_id)
        WHERE s.season = %(season)s
        """, {"season": season}):
        info[r["opta_code"]] = dict(r)
    missing = [p for p in squad if p not in info]
    if missing:
        raise NoData(f"squad players with no snapshot: {missing}")

    points: dict[str, list[float]] = {}
    window = [d, d + 1, d + 2]
    for r in conn.execute(
        "SELECT opta_code, gameweek, SUM(pred_points) AS pts FROM predictions_gw "
        "WHERE season = %s AND decision_gw = %s AND model_version = %s AND gameweek BETWEEN %s AND %s "
        "GROUP BY opta_code, gameweek", (season, d, pred["model_version"], d, d + 2)):
        points.setdefault(r["opta_code"], [0.0, 0.0, 0.0])[r["gameweek"] - d] = r["pts"] or 0.0

    positions = {c: i["position"] for c, i in info.items()}
    clubs = {c: i["club_id"] for c, i in info.items()}
    price = {c: i["now_cost"] for c, i in info.items()}
    start = {c: i["now_cost"] - (i["cost_change_start"] or 0) for c, i in info.items()}
    paid = t.purchase_prices(squad, transfers, freehit_gws, start)
    sell = {p: t.selling_price(paid[p], price[p]) for p in squad}

    # P(plays) from the two-part model only: P = pred_points / pred_points_if_plays, both
    # from the SAME version (never mix versions). Missing -> 1 (no cover), counted below.
    p_play: dict[str, list[float]] = {}
    has_two_part: set[str] = set()
    for r in conn.execute(
        "SELECT opta_code, gameweek, pred_points, pred_points_if_plays FROM predictions_gw "
        "WHERE season = %s AND decision_gw = %s AND model_version = %s AND gameweek BETWEEN %s AND %s",
        (season, d, queries.IF_PLAYS_VERSION, d, d + 2)):
        p_play.setdefault(r["opta_code"], [1.0, 1.0, 1.0])[r["gameweek"] - d] = t.p_plays(
            r["pred_points"], r["pred_points_if_plays"])
        if (r["pred_points_if_plays"] or 0) > 0:
            has_two_part.add(r["opta_code"])
    no_p = [p for p in squad if p not in has_two_part]

    # Buy candidates: only players the model has predictions for (anyone else scores 0
    # and can never raise the team's value).
    pool = [c for c in points if c in info and info[c]["position"] in t.POSITIONS]
    cands = t.candidates(squad, pool, positions, clubs, price, sell, bank, points, free, p_play)
    detail = t.squad_detail(squad, positions, points, p_play)
    per_gw = [x["value"] for x in detail]

    # Who is in the best XI in each week: shown as the number of weeks (of 3).
    xi_weeks = {p: sum(p in x["xi_ids"] for x in detail) for p in squad}

    factors = _factors(conn, season, d, info, p_play)
    rows = []
    for p in squad:
        i = info[p]
        f = factors[p]
        rows.append({
            "opta_code": p, "position": i["position"], "name": i["name"], "club": i["club"],
            "now": price[p], "paid": paid[p], "sell": sell[p],
            "points": points.get(p, [0.0] * 3), "has_prediction": p in points,
            "xi_weeks": xi_weeks[p], "factors": f,
            "sell_drop_costs": t.sell_drop_costs(f["trend"], paid[p], price[p]),
        })
    rows.sort(key=lambda r: (t.POSITIONS.index(r["position"]), -sum(r["points"])))

    def label(c):
        return {"opta_code": c, "name": info[c]["name"], "club": info[c]["club"],
                "position": info[c]["position"]}
    for c in cands:
        o, i = c["out"], c["in"]
        c["buy_rise_blocks"] = t.buy_rise_blocks(factors[i]["trend"], c["bank_after"])
        c["sell_drop_costs"] = t.sell_drop_costs(
            factors[o]["trend"], paid[o], price[o])
        c["out_factors"], c["in_factors"] = factors[o], factors[i]
        c["out"], c["in"] = label(o), label(i)

    return {
        "model_version": pred["model_version"], "decision_gw": d, "pick_gw": pick_gw,
        "free": free, "squad": rows, "bank": bank, "value_per_gw": per_gw,
        "value": sum(per_gw), "no_prediction": sum(1 for r in rows if not r["has_prediction"]),
        "candidates": cands, "roll": t.roll(free), "applied_transfers": len(applied),
        "cover_per_gw": [x["cover"] for x in detail],
        "cover_info": [x["cover_info"] for x in detail],
        "no_p_plays": [info[p]["name"] for p in no_p],
        "elapsed": time.perf_counter() - t0,
    }


def _factors(conn, season: str, d: int, info: dict, p_play: dict) -> dict[str, dict[str, Any]]:
    """Every factor 012d will weigh, per player (all players with a snapshot).

    p: P(plays) per window gameweek. outlook: fixture outlook of his club (GW D+3..D+7).
    trend / net_transfers / cost_change_event / owned: price signals from his own latest
    snapshot row; the 5 % cut-offs come from the players in the newest snapshot, so
    stale rows of players who left the league do not distort them.
    riser: score_delta from stats.risers (MID/FWD: dX, DEF/GKP: dC), None if not listed.
    xgi90, minutes_share, points_per_m: this season (from the same per-match data the
    Risers page uses), None without minutes.
    """
    fixtures = [dict(r) for r in conn.execute(
        "SELECT gameweek, team_h, team_a, team_h_difficulty, team_a_difficulty "
        "FROM fixtures WHERE season = %s AND gameweek BETWEEN %s AND %s",
        (season, d + t.OUTLOOK_FIRST, d + t.OUTLOOK_FIRST + len(t.OUTLOOK_WEIGHTS) - 1))]
    outlook = t.club_outlooks(fixtures, d)

    newest = max((i["snapshot_ts"] for i in info.values()), default=None)
    low, high = t.trend_cutoffs(
        [i["net_transfers"] or 0 for i in info.values() if i["snapshot_ts"] == newest])

    inputs = queries.risers_input(conn, season)
    kappa = queries.clean_sheet_kappa(conn, season)
    riser = {}
    for pos in t.POSITIONS:
        for r in stats.risers(inputs, pos, kappa):
            riser[r["code"]] = r["score_delta"]
    season_q = {}
    for p in inputs:
        mins = sum(m["min"] for m in p["matches"])
        n = len(p["matches"])
        cur = info.get(p["code"], {}).get("now_cost")
        season_q[p["code"]] = {
            "xgi90": sum(m["xgi"] for m in p["matches"]) / mins * 90 if mins else None,
            "minutes_share": mins / (90 * n) if n else None,
            "points_per_m": sum(m["pts"] for m in p["matches"]) / (cur / 10) if cur else None,
        }

    out = {}
    for code, i in info.items():
        q = season_q.get(code, {})
        out[code] = {
            "p": p_play.get(code, [1.0, 1.0, 1.0]),
            "outlook": outlook.get(i["club_id"], 0.0),
            "trend": t.trend(i["net_transfers"], low, high),
            "net_transfers": i["net_transfers"], "cost_change_event": i["cost_change_event"],
            "owned": i["selected_by_percent"],
            "riser": riser.get(code),
            "xgi90": q.get("xgi90"), "minutes_share": q.get("minutes_share"),
            "points_per_m": q.get("points_per_m"),
        }
    return out
