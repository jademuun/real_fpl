"""Load the tracked team and the predictions (read-only), then run the transfer search.

The pure logic is in `transform/transfers.py`. The DB is opened with a read-only
session (db.connect(readonly=True)), as `llm.top_predictions` does: this task must never write it.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import psycopg

from . import db
from .config import load_config
from .transform import difficulty, set_pieces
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


def load_and_search(free: int = 1, dsn=None, now: datetime | None = None) -> dict[str, Any]:
    conn = _connect(dsn)
    try:
        try:
            return _run(conn, free, now or datetime.now(timezone.utc))
        except REFRESHING as exc:
            raise NoData(f"data refreshing or table missing: {exc}") from None
    finally:
        conn.close()


def load_squad(conn: psycopg.Connection, now: datetime) -> dict[str, Any]:
    """Everything both `transfers` and `free-hit` need: the current squad and the predictions.

    Keys: season, pred (live_predictions row), d (decision GW), entry, pick_gw, freehit_gws,
    squad (15 opta_codes), bank, info, points, p_play, price, sell, positions, clubs, no_p.
    Read-only. `now` is unused here but kept so callers share one signature.
    """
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

    return {
        "season": season, "pred": pred, "d": d, "entry": entry, "pick_gw": pick_gw,
        "freehit_gws": freehit_gws, "squad": squad, "bank": bank, "info": info,
        "points": points, "p_play": p_play, "price": price, "sell": sell,
        "positions": positions, "clubs": clubs, "no_p": no_p, "paid": paid,
        "applied": applied,
    }


def _run(conn: psycopg.Connection, free: int, now: datetime) -> dict[str, Any]:
    t0 = time.perf_counter()
    L = load_squad(conn, now)
    season, pred, d, pick_gw = L["season"], L["pred"], L["d"], L["pick_gw"]
    squad, bank, info, points, p_play = L["squad"], L["bank"], L["info"], L["points"], L["p_play"]
    price, sell, positions, clubs = L["price"], L["sell"], L["positions"], L["clubs"]
    paid, applied, no_p = L["paid"], L["applied"], L["no_p"]

    # Buy candidates: only players the model has predictions for (anyone else scores 0
    # and can never raise the team's value).
    pool = [c for c in points if c in info and info[c]["position"] in t.POSITIONS]
    cands = t.candidates(squad, pool, positions, clubs, price, sell, bank, points, free, p_play)
    detail = t.squad_detail(squad, positions, points, p_play)
    per_gw = [x["value"] for x in detail]

    # Who is in the best XI in each week: shown as the number of weeks (of 3).
    xi_weeks = {p: sum(p in x["xi_ids"] for x in detail) for p in squad}

    factors = _factors(conn, season, d, info, p_play)
    for code, rest in rest_factors(conn, season, d, info, now).items():
        factors[code].update(rest)
    sp_info = (queries.set_piece_view(conn, season) or {}).get("players", {})
    sp = lambda code: set_pieces.plain(sp_info.get(code))     # '' = no role / no data
    rows = []
    for p in squad:
        i = info[p]
        f = factors[p]
        rows.append({
            "opta_code": p, "position": i["position"], "name": i["name"], "club": i["club"],
            "set_pieces": sp(p),
            "now": price[p], "paid": paid[p], "sell": sell[p],
            "points": points.get(p, [0.0] * 3), "has_prediction": p in points,
            "xi_weeks": xi_weeks[p], "factors": f,
            "sell_drop_costs": t.sell_drop_costs(f["trend"], paid[p], price[p]),
        })
    rows.sort(key=lambda r: (t.POSITIONS.index(r["position"]), -sum(r["points"])))

    def label(c):
        return {"opta_code": c, "name": info[c]["name"], "club": info[c]["club"],
                "position": info[c]["position"], "set_pieces": sp(c)}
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

    p: P(plays) per window gameweek. outlook: fixture outlook of his club for his position's side (GW D+3..D+7), None if a fixture
    in the range has no rating.
    trend / net_transfers / cost_change_event / owned: price signals from his own latest
    snapshot row; the 5 % cut-offs come from the players in the newest snapshot, so
    stale rows of players who left the league do not distort them.
    riser: score_delta from stats.risers (MID/FWD: dX, DEF/GKP: dC), None if not listed.
    xgi90, minutes_share, points_per_m: this season (from the same per-match data the
    Risers page uses), None without minutes.
    """
    fixtures = [dict(r) for r in conn.execute(
        "SELECT gameweek, team_h, team_a "
        "FROM fixtures WHERE season = %s AND gameweek BETWEEN %s AND %s",
        (season, d + t.OUTLOOK_FIRST, d + t.OUTLOOK_FIRST + len(t.OUTLOOK_WEIGHTS) - 1))]
    # The same ratings loader as the pages, so both agree; capped at t <= D inside.
    outlook = t.club_outlooks(fixtures, d, queries.ratings_for(conn, season))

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
            # his position's side of his club's outlook; None = a fixture without a rating
            "outlook": outlook.get(i["club_id"], {}).get(difficulty.side_for(i["position"]), 0.0),
            "trend": t.trend(i["net_transfers"], low, high),
            "net_transfers": i["net_transfers"], "cost_change_event": i["cost_change_event"],
            "owned": i["selected_by_percent"],
            "riser": riser.get(code),
            "xgi90": q.get("xgi90"), "minutes_share": q.get("minutes_share"),
            "points_per_m": q.get("points_per_m"),
        }
    return out


def _utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def rest_factors(conn, season: str, d: int, info: dict, now: datetime) -> dict[str, dict[str, Any]]:
    """The "may be rested" note and the plain facts behind it, per player in `info`.

    may_be_rested: see t.may_be_rested. Information only; nothing here feeds the search.
    age: at the club's next league match (today in a blank gameweek), None if unknown.
    minutes_7d: league + cup minutes in finished matches of the 7 days before `now`. None when a
      match in that week has no usable line-up for him, because a sum without it is too low.
    cup_after: the club's cup match within 4.5 days after that league match, or None:
      {competition, opponent, kickoff_utc}.
    """
    # Two lookups, not a try/except: a failed query would abort the whole transaction.
    has_cups = all(db.has_table(conn, name) for name in ("cup_fixtures", "cup_player_match"))
    since = now - t.LOAD_WINDOW
    births = {r["opta_code"]: r["birth_date"] for r in conn.execute(
        "SELECT opta_code, birth_date FROM players")}

    next_kickoff: dict[int, datetime] = {}
    for r in conn.execute(
            "SELECT team_h, team_a, kickoff_utc FROM fixtures WHERE season = %s AND gameweek = %s "
            "AND kickoff_utc IS NOT NULL ORDER BY kickoff_utc", (season, d)):
        for club in (r["team_h"], r["team_a"]):
            next_kickoff.setdefault(club, _utc(r["kickoff_utc"]))

    # A finished league match counts once its stats are in. Until then everyone has a
    # 0-minute row (see queries.risers_input), which would look like a match he missed.
    starts: dict[str, list[int]] = {}
    minutes: dict[str, int] = {}
    unknown_clubs: set[int] = set()      # a match this week whose minutes we don't have
    league = conn.execute(
        """
        SELECT f.fpl_fixture_id, f.team_h, f.team_a, f.kickoff_utc,
               COALESCE((SELECT SUM(g.minutes) FROM player_gw g WHERE g.season = f.season
                         AND g.fpl_fixture_id = f.fpl_fixture_id), 0) > 0 AS settled
        FROM fixtures f WHERE f.season = %s AND f.finished = 1 AND f.kickoff_utc IS NOT NULL
        """, (season,)).fetchall()
    settled = {}
    for r in league:
        if r["settled"]:
            settled[r["fpl_fixture_id"]] = _utc(r["kickoff_utc"])
        elif since < _utc(r["kickoff_utc"]) <= now:
            unknown_clubs |= {r["team_h"], r["team_a"]}
    for r in conn.execute(
            "SELECT opta_code, fpl_fixture_id, minutes, starts FROM player_gw WHERE season = %s "
            "ORDER BY kickoff_utc, fpl_fixture_id", (season,)):
        kickoff = settled.get(r["fpl_fixture_id"])
        if kickoff is None:
            continue
        starts.setdefault(r["opta_code"], []).append(r["starts"] or 0)
        if since < kickoff <= now:
            minutes[r["opta_code"]] = minutes.get(r["opta_code"], 0) + (r["minutes"] or 0)

    cups: dict[int, list[dict[str, Any]]] = {}        # fpl_team_id -> its cup matches
    lineups: dict[int, dict[str, int]] = {}           # pl_fixture_id -> {opta_code: minutes}
    n_started: dict[tuple[int, int], int] = {}        # (pl_fixture_id, fpl_team_id) -> starters
    if has_cups:
        # cup tables use the Premier League's club ids, FPL's tables their own per-season ones.
        fpl_id = {r["pl_team_id"]: r["fpl_team_id"] for r in conn.execute(
            "SELECT pl_team_id, fpl_team_id FROM teams WHERE season = %s AND pl_team_id IS NOT NULL",
            (season,))}
        for r in conn.execute(
                "SELECT * FROM cup_fixtures WHERE season = %s AND kickoff_utc IS NOT NULL", (season,)):
            for side, other in (("home", "away"), ("away", "home")):
                club = fpl_id.get(r[f"{side}_pl_team_id"])
                if club is not None:
                    cups.setdefault(club, []).append({
                        "id": r["pl_fixture_id"], "status": r["status"],
                        "kickoff": _utc(r["kickoff_utc"]), "kickoff_utc": r["kickoff_utc"],
                        "competition": r["competition"], "opponent": r[f"{other}_name"]})
        for r in conn.execute(
                "SELECT m.* FROM cup_player_match m JOIN cup_fixtures f USING (pl_fixture_id) "
                "WHERE f.season = %s AND f.status = 'C' AND f.kickoff_utc IS NOT NULL", (season,)):
            lineups.setdefault(r["pl_fixture_id"], {})[r["opta_code"]] = r["minutes"]
            key = (r["pl_fixture_id"], fpl_id.get(r["pl_team_id"]))
            n_started[key] = n_started.get(key, 0) + r["started"]
    recent_cups = {m["id"] for ms in cups.values() for m in ms
                   if m["status"] == "C" and since < m["kickoff"] <= now}
    for match in recent_cups:
        for code, mins in lineups.get(match, {}).items():
            minutes[code] = minutes.get(code, 0) + mins

    out = {}
    for code, i in info.items():
        club = i["club_id"]
        matches = cups.get(club, [])
        kickoff = next_kickoff.get(club)
        last = t.last_finished_cup(matches)
        # No line-up at all, or the API forgot a starter (10 listed) and he isn't in it: that
        # could be him, so "didn't play" would be a guess (docs/contracts.md, cup matches).
        unknown = club in unknown_clubs or any(
            m["id"] in recent_cups and code not in lineups.get(m["id"], {})
            and n_started.get((m["id"], club), 0) < 11 for m in matches)
        age = t.age_on(births.get(code), kickoff or now)
        after = t.cup_after(matches, kickoff)
        out[code] = {
            "age": age,
            "minutes_7d": None if unknown else minutes.get(code, 0),
            "cup_after": after and {k: after[k] for k in ("competition", "opponent", "kickoff_utc")},
            "may_be_rested": t.may_be_rested(
                i["position"], age, starts.get(code, []),
                lineups.get(last["id"], {}).get(code) if last else None,
                last["kickoff"] if last else None, kickoff),
        }
    return out
