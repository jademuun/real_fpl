"""Read-only queries behind the web pages.

Same rule as `transform/`: plain functions, a connection in and plain dicts out,
with no web framework in sight. That keeps every query testable against a tiny
database without starting a server, and keeps the routes in app.py thin: they
only decide *which* query to run and *which* template renders the answer.

Every function takes `season` explicitly instead of guessing it from the data,
so a test can build a one-season database and the app decides what "current"
means in one place (config/sources.yaml).
"""

from __future__ import annotations

import math
import psycopg
from datetime import datetime, timezone
from typing import Any

from .. import db
from ..transform import difficulty as diff
from ..transform import news as news_text
from ..transform import set_pieces

POSITIONS = ("GKP", "DEF", "MID", "FWD")

# Whitelist of sortable columns: the key comes from the URL (?sort=price), the
# value is the SQL that sorts by it. User input only ever *selects* a key from
# this dict and is never pasted into the SQL text, which is what makes
# `ORDER BY {expr}` safe. Placeholders (%s) can't be used for ORDER BY columns,
# so a whitelist is the standard answer.
SORTS: dict[str, str] = {
    "name": "lower(p.web_name)",
    "team": "t.short_name",
    "pos": "COALESCE(sp.position, p.position)",
    "price": "s.now_cost",
    "form": "s.form",
    "selected": "s.selected_by_percent",
    "points": "s.total_points",
    # Only meaningful when predictions exist; otherwise every row is NULL and
    # the sort is a no-op rather than an error.
    "pred": "pg.pred_points",
}
DEFAULT_SORT = "points"


def _rows(cur: psycopg.Cursor) -> list[dict[str, Any]]:
    return [dict(r) for r in cur.fetchall()]


def teams(conn: psycopg.Connection, season: str) -> list[dict[str, Any]]:
    return _rows(
        conn.execute(
            "SELECT fpl_team_id, name, short_name FROM teams WHERE season = %s ORDER BY name",
            (season,),
        )
    )


def latest_snapshot_ts(conn: psycopg.Connection, season: str) -> str | None:
    row = conn.execute(
        "SELECT MAX(snapshot_ts) FROM player_snapshots WHERE season = %s", (season,)
    ).fetchone()
    return row[0] if row else None


def latest_players(
    conn: psycopg.Connection,
    season: str,
    *,
    pos: str | None = None,
    team: int | None = None,
    q: str | None = None,
    max_price: float | None = None,
    sort: str = DEFAULT_SORT,
    desc: bool = True,
    pred: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Every player in the season's most recent snapshot, filtered and sorted.

    One snapshot run writes one row per player under the same snapshot_ts, so
    "latest state" is simply the rows carrying the largest timestamp.

    Position and club come from season_players (who he is *this season*), with
    players as a fallback: `players` is current-state only and has no position
    at all for players backfilled from older seasons.
    """
    if sort not in SORTS:
        sort = DEFAULT_SORT

    where = ["s.snapshot_ts = (SELECT MAX(snapshot_ts) FROM player_snapshots WHERE season = %(season)s)"]
    params: dict[str, Any] = {"season": season}
    if pos in POSITIONS:
        where.append("COALESCE(sp.position, p.position) = %(pos)s")
        params["pos"] = pos
    if team is not None:
        where.append("t.fpl_team_id = %(team)s")
        params["team"] = team
    if q:
        # Match any of the name fields, so "Bruno" and "Fernandes" both work.
        where.append(
            "(p.web_name ILIKE %(q)s OR p.first_name ILIKE %(q)s OR p.second_name ILIKE %(q)s)"
        )
        params["q"] = f"%{q}%"
    if max_price is not None:
        where.append("s.now_cost <= %(max_cost)s")
        # Prices are stored in tenths of a million (FPL's unit); the page talks in £m.
        params["max_cost"] = round(max_price * 10)

    if pred:
        # The live prediction for the very next gameweek (horizon 0), from one
        # model. A LEFT JOIN so players the model skipped still appear.
        pred_select = "pg.pred_points, pg.n_fixtures"
        pred_join = """
        LEFT JOIN predictions_gw pg
               ON pg.season = %(season)s AND pg.opta_code = s.opta_code
              AND pg.decision_gw = %(decision_gw)s AND pg.gameweek = %(decision_gw)s
              AND pg.model_version = %(model_version)s"""
        params.update(decision_gw=pred["decision_gw"], model_version=pred["model_version"])
    else:
        pred_select = "NULL AS pred_points, NULL AS n_fixtures"
        pred_join = ""

    # Push NULLs last either way so "no value" never tops the table. (The IS NULL key does
    # it explicitly; engines disagree on where NULLs go by default.)
    direction = "DESC" if desc else "ASC"
    sort_expr = SORTS[sort]
    if sort == "pred" and not pred:
        sort_expr = "CAST(NULL AS DOUBLE PRECISION)"   # no predictions: the sort is a no-op
    sql = f"""
        SELECT s.opta_code, p.web_name, p.first_name, p.second_name,
               COALESCE(sp.position, p.position) AS position,
               t.short_name AS team, t.fpl_team_id,
               s.now_cost / 10.0 AS price,
               s.form, s.selected_by_percent, s.total_points,
               s.status, s.news, s.chance_of_playing_next_round,
               {pred_select}
        FROM player_snapshots s
        JOIN players p ON p.opta_code = s.opta_code
        LEFT JOIN season_players sp ON sp.opta_code = s.opta_code AND sp.season = %(season)s
        LEFT JOIN teams t ON t.season = %(season)s
                         AND t.fpl_team_id = COALESCE(sp.fpl_team_id, p.fpl_team_id)
        {pred_join}
        WHERE {' AND '.join(where)}
        ORDER BY {sort_expr} IS NULL, {sort_expr} {direction}, lower(p.web_name)
    """
    return _rows(conn.execute(sql, params))


def player_header(
    conn: psycopg.Connection, opta_code: str, season: str
) -> dict[str, Any] | None:
    """Who the player is, plus his latest snapshot if he has one this season.

    Returns None for an unknown opta_code so the route can answer 404.
    """
    row = conn.execute(
        """
        SELECT p.opta_code, p.web_name, p.first_name, p.second_name, p.birth_date,
               COALESCE(sp.position, p.position) AS position,
               t.name AS team, t.short_name AS team_short,
               s.now_cost / 10.0 AS price, s.status, s.news,
               s.chance_of_playing_next_round, s.selected_by_percent, s.form,
               s.total_points, s.snapshot_ts
        FROM players p
        LEFT JOIN season_players sp ON sp.opta_code = p.opta_code AND sp.season = %(season)s
        LEFT JOIN teams t ON t.season = %(season)s
                         AND t.fpl_team_id = COALESCE(sp.fpl_team_id, p.fpl_team_id)
        LEFT JOIN player_snapshots s
               ON s.opta_code = p.opta_code
              AND s.snapshot_ts = (SELECT MAX(snapshot_ts) FROM player_snapshots
                                   WHERE season = %(season)s AND opta_code = p.opta_code)
        WHERE p.opta_code = %(code)s
        """,
        {"code": opta_code, "season": season},
    ).fetchone()
    return dict(row) if row else None


def player_seasons(conn: psycopg.Connection, opta_code: str) -> list[str]:
    """Seasons this player has match rows for, newest first."""
    cur = conn.execute(
        "SELECT DISTINCT season FROM player_gw WHERE opta_code = %s ORDER BY season DESC",
        (opta_code,),
    )
    return [r[0] for r in cur.fetchall()]


def player_season_context(
    conn: psycopg.Connection, opta_code: str, season: str
) -> dict[str, Any] | None:
    """Position and club *in that season*, which may differ from today's.

    This is why season_players exists: showing a 2024-25 season under the club
    the player is at now would leak the present into history.
    """
    row = conn.execute(
        """
        SELECT sp.position, t.name AS team, t.short_name AS team_short
        FROM season_players sp
        LEFT JOIN teams t ON t.season = sp.season AND t.fpl_team_id = sp.fpl_team_id
        WHERE sp.opta_code = %s AND sp.season = %s
        """,
        (opta_code, season),
    ).fetchone()
    return dict(row) if row else None


def player_gameweeks(
    conn: psycopg.Connection, opta_code: str, season: str
) -> list[dict[str, Any]]:
    """One row per match (a double gameweek gives two rows for the same GW)."""
    return _rows(
        conn.execute(
            """
            SELECT g.gameweek, g.kickoff_utc, g.was_home,
                   o.short_name AS opponent,
                   g.minutes, g.goals_scored, g.assists,
                   g.expected_goals, g.expected_assists,
                   g.bonus, g.total_points, g.xp,
                   g.value / 10.0 AS price
            FROM player_gw g
            LEFT JOIN teams o ON o.season = g.season AND o.fpl_team_id = g.opponent_team
            WHERE g.opta_code = %s AND g.season = %s
            ORDER BY g.gameweek, g.kickoff_utc NULLS FIRST
            """,
            (opta_code, season),
        )
    )


def per_gameweek_series(matches: list[dict[str, Any]]) -> dict[str, list]:
    """Collapse matches to one point per gameweek, for the charts.

    Points add up across a double gameweek (that's how FPL scores it); price is
    the same for both matches, so the last one is kept.
    """
    by_gw: dict[int, dict[str, Any]] = {}
    for m in matches:
        gw = by_gw.setdefault(m["gameweek"], {"points": 0, "price": None})
        gw["points"] += m["total_points"] or 0
        gw["price"] = m["price"]
    gws = sorted(by_gw)
    return {
        "gameweeks": gws,
        "points": [by_gw[g]["points"] for g in gws],
        "price": [by_gw[g]["price"] for g in gws],
    }


def next_gameweek(conn: psycopg.Connection, season: str) -> int | None:
    """The earliest gameweek that still has an unplayed fixture."""
    row = conn.execute(
        "SELECT MIN(gameweek) FROM fixtures WHERE season = %s AND finished = 0 "
        "AND gameweek IS NOT NULL",
        (season,),
    ).fetchone()
    return row[0] if row else None


def upcoming_gameweek(
    conn: psycopg.Connection, season: str, now: datetime | None = None
) -> int | None:
    """The next gameweek whose matches haven't started: the one transfers are for.

    By the clock, not by `fixtures.finished`: that flag is only as fresh as the
    last fetch (every snapshot now, but a laptop copy can be older), so a
    long-finished gameweek can still look unplayed. Kickoff times are known
    all season. This is "the first gameweek whose first kickoff is still
    ahead", which is a few hours later than the real deadline (~90 min before it), close enough for display.
    `now` is a parameter so tests don't depend on the date they run.
    """
    now = now or datetime.now(timezone.utc)
    row = conn.execute(
        """
        SELECT MIN(gameweek) FROM (
            SELECT gameweek, MIN(kickoff_utc) AS first_kickoff FROM fixtures
            WHERE season = %s AND gameweek IS NOT NULL GROUP BY gameweek) fg
        WHERE first_kickoff > %s
        """,
        # Same text format as stored ("2026-08-21T19:00:00Z"), so the string
        # comparison is also a time comparison.
        (season, now.strftime("%Y-%m-%dT%H:%M:%SZ")),
    ).fetchone()
    return row[0] if row else None


def ratings_for(conn: psycopg.Connection, season: str) -> diff.Ratings:
    """This season's `team_ratings` (task 005, contract in docs/contracts.md) as a lookup.

    The one loader every page and the transfer advice use, so they agree. A missing or empty
    table gives an empty Ratings, which answers "no rating" for everything (never FPL's number).
    """
    if not _has_table(conn, "team_ratings"):
        return diff.Ratings()
    return diff.Ratings(conn.execute(
        'SELECT t, team, att, "def", mu, home FROM team_ratings WHERE season = %s', (season,)))


def _fixture_view(ratings: diff.Ratings, gameweek: int, club: int, opp: int, venue: str) -> dict[str, Any]:
    """Our difficulty for one club's fixture: attack, defence, and the two clubs' xG forecast."""
    return ratings.fixture(gameweek, club, opp, venue == "H")


def _team_fixtures(
    conn: psycopg.Connection, season: str, gws: list[int]
) -> dict[int, dict[int, list[dict[str, Any]]]]:
    """{fpl_team_id: {gameweek: [fixture, ...]}} for these gameweeks, each
    fixture seen from that team's side: its opponent, venue and our own difficulty
    (attack, defence, and the xg_for / xg_against forecast; None without a rating), plus `club`,
    the team's own short name, so a tooltip can name both clubs in the xG forecast.
    Shared by player_fixtures, easiest_teams and fixture_grid so all read fixtures the same way."""
    names = {r["fpl_team_id"]: r for r in teams(conn, season)}
    ratings = ratings_for(conn, season)
    by_team: dict[int, dict[int, list[dict[str, Any]]]] = {}
    for f in conn.execute(
        """
        SELECT fpl_fixture_id, gameweek, kickoff_utc, team_h, team_a
        FROM fixtures WHERE season = %s AND gameweek BETWEEN %s AND %s
        ORDER BY kickoff_utc NULLS FIRST
        """,
        (season, gws[0], gws[-1]),
    ):
        for team_id, opp_id, venue in (
            (f["team_h"], f["team_a"], "H"),
            (f["team_a"], f["team_h"], "A"),
        ):
            opp = names.get(opp_id)
            by_team.setdefault(team_id, {}).setdefault(f["gameweek"], []).append({
                "fixture_id": f["fpl_fixture_id"], "kickoff_utc": f["kickoff_utc"],
                "club": names[team_id]["short_name"] if team_id in names else "?",
                "opponent": opp["short_name"] if opp else "?",
                "opponent_name": opp["name"] if opp else "?",
                "venue": venue,
                **_fixture_view(ratings, f["gameweek"], team_id, opp_id, venue),
            })
    return by_team


EASE_TOP = diff.HARDEST + 1    # a match counts 11 - difficulty: 10 for the easiest, 1 for the hardest


def easiest_teams(
    conn: psycopg.Connection, season: str, from_gw: int, n: int = 5, k: int = 3,
    side: str = diff.ATTACK,
) -> list[dict[str, Any]]:
    """The k clubs with the easiest next n gameweeks, for one side (attack or defence).

    Each match scores an "ease" of 11 - difficulty (our 1-10 scale), so the easiest match is
    worth 10 and the hardest 1. Summed, not averaged: a double gameweek is two chances to score
    and adds two matches' worth, and a blank gameweek adds nothing, which is how they play out in
    FPL points. Ties go to the lower average difficulty, then the name, so the order is stable.

    A club with an unrated match in the range is not ranked ("ranked": False, ease and average
    None) and goes last: a sum without that match would be too low. Clubs with no match in the
    range are left out.
    """
    side = side if side in diff.SIDES else diff.ATTACK
    gws = list(range(from_gw, from_gw + n))
    by_team = _team_fixtures(conn, season, gws)
    rated, unrated = [], []
    for t in teams(conn, season):
        team_gws = by_team.get(t["fpl_team_id"], {})
        matches = [f for gw in gws for f in team_gws.get(gw, [])]
        if not matches:
            continue
        ds = [f[side] for f in matches]
        ok = all(d is not None for d in ds)
        row = {
            "fpl_team_id": t["fpl_team_id"], "short_name": t["short_name"], "name": t["name"],
            "ranked": ok,
            "ease": sum(EASE_TOP - d for d in ds) if ok else None,
            "avg_difficulty": sum(ds) / len(ds) if ok else None,
            "n_matches": len(matches),
            "entries": [{"gameweek": gw,
                         "fixtures": [{**f, "side": side, "pred": None} for f in team_gws.get(gw, [])]}
                        for gw in gws],
        }
        (rated if ok else unrated).append(row)
    rated.sort(key=lambda t: (-t["ease"], t["avg_difficulty"], t["name"]))
    unrated.sort(key=lambda t: t["name"])
    return (rated + unrated)[:k]


def prediction_gap(
    pred: dict[str, Any] | None, upcoming: int | None, last_gw: int = 38, horizon: int = 3
) -> dict[str, Any] | None:
    """Why fewer than `horizon` gameweeks have a prediction, or None when nothing is missing.

    The model predicts `horizon` gameweeks from the deadline it ran before (decision_gw), so
    once that deadline has passed fewer of the *next* gameweeks are covered. That is correct but
    looks like a bug, so the pages explain it. What could be covered is min(horizon, gameweeks
    left in the season), counted from `upcoming`; the missing ones are those after the last
    gameweek the predictions reach. No predictions at all is a different message: None here.
    """
    if not pred or upcoming is None or upcoming > last_gw:
        return None
    wanted = range(upcoming, min(upcoming + horizon, last_gw + 1))
    ends = min(pred["decision_gw"] + horizon - 1, last_gw)
    missing = [gw for gw in wanted if gw > ends]
    if not missing:
        return None
    return {"made_before": pred["decision_gw"], "ends": ends, "missing": missing,
            "missing_text": f"GW{missing[0]}" + (f"–{missing[-1]}" if len(missing) > 1 else "")}


def player_fixtures(
    conn: psycopg.Connection,
    season: str,
    codes: set[str] | list[str],
    from_gw: int,
    n: int = 5,
    pred: dict[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Each player's next n gameweeks: opponent, venue, our difficulty, prediction.

    Every fixture carries `side`: "attack" for a FWD or MID, "defence" for a DEF or GKP (from his
    position in season_players), the side whose difficulty colours his chip.

    {opta_code: [{"gameweek": 15, "fixtures": [...]}, ...]}, one entry per
    gameweek. `fixtures` is a list for the same reason as in fixture_grid: 2
    entries in a double gameweek, none in a blank one.

    The club is the player's club *now* (season_players), which is the right
    one for matches still to come. `pred` is the expected points for that one
    match from the `predictions` table, for the live model and deadline, or
    None where it doesn't cover the match (beyond its 3-gameweek horizon, or
    predictions made before an earlier deadline and not rerun since).
    """
    codes = [c for c in codes if c]
    if not codes:
        return {}
    gws = list(range(from_gw, from_gw + n))
    marks = ",".join(["%s"] * len(codes))
    club, side = {}, {}
    for r in conn.execute(
        f"SELECT opta_code, fpl_team_id, position FROM season_players "
        f"WHERE season = %s AND opta_code IN ({marks})", (season, *codes)):
        club[r[0]], side[r[0]] = r[1], diff.side_for(r[2])
    by_team = _team_fixtures(conn, season, gws)

    preds: dict[tuple[str, int], float] = {}
    if pred and _has_table(conn, "predictions"):
        preds = {(r[0], r[1]): r[2] for r in conn.execute(
            f"""
            SELECT opta_code, fpl_fixture_id, pred_points FROM predictions
            WHERE season = %s AND decision_gw = %s AND model_version = %s
              AND opta_code IN ({marks})
            """,
            (season, pred["decision_gw"], pred["model_version"], *codes))}

    out = {}
    for code in codes:
        if code not in club:
            # Not in this season's squad lists (left the league; seen on a past
            # season's Stats page): no fixtures, rather than five fake blanks.
            continue
        team_gws = by_team.get(club[code], {})
        out[code] = [
            {"gameweek": gw,
             "fixtures": [{**f, "side": side[code], "pred": preds.get((code, f["fixture_id"]))}
                          for f in team_gws.get(gw, [])]}
            for gw in gws
        ]
    return out


def fixture_grid(
    conn: psycopg.Connection, season: str, from_gw: int, n_gw: int = 5, side: str = diff.ATTACK
) -> dict[str, Any]:
    """Teams x gameweeks, each cell a list of that team's fixtures in that GW.

    A cell is a *list* because a gameweek can hold two matches for a team
    (double gameweek) or none (blank gameweek). Both matter a lot in FPL, so the
    grid must not assume exactly one.

    Every fixture is stored once, home-team-first; here it is emitted twice, once from each
    side. The difficulty depends on the opponent and the venue only, so the same fixture is the
    same number for every club; only the xG forecast differs. `side` picks which number (attack
    or defence) each chip shows, as `number`.
    """
    side = side if side in diff.SIDES else diff.ATTACK
    gws = list(range(from_gw, from_gw + n_gw))
    team_rows = teams(conn, season)
    by_team = _team_fixtures(conn, season, gws)
    rows = [
        {"team": t["name"], "short_name": t["short_name"],
         "cells": [[{**f, "side": side, "number": f[side]}
                    for f in by_team.get(t["fpl_team_id"], {}).get(gw, [])] for gw in gws]}
        for t in team_rows
    ]
    return {"gameweeks": gws, "rows": rows, "side": side, "has_ratings": bool(ratings_for(conn, season))}


# --- predictions (contract: CLAUDE.md, "Contract: predictions") -------------

def _has_table(conn: psycopg.Connection, name: str) -> bool:
    # A catalog check, never "run the query and catch the error": in Postgres a failed
    # statement poisons the whole transaction until a rollback. Also finds views.
    return db.has_table(conn, name)


def set_piece_view(conn: psycopg.Connection, season: str) -> dict[str, Any] | None:
    """Set-piece roles, current and recent changes (transform/set_pieces.analyse), or None when
    the table is missing or has no usable fetch for the season: callers then show nothing."""
    if not _has_table(conn, "set_piece_orders"):
        return None
    rows = conn.execute(
        "SELECT fetched_at, gameweek, opta_code, penalties_order, corners_order, direct_fk_order "
        "FROM set_piece_orders WHERE season = %s AND gameweek IS NOT NULL", (season,)).fetchall()
    return set_pieces.analyse(dict(r) for r in rows)


# S ("if he plays") and the advice's P come from this version, and since task 003d it is also the
# version the UI shows (model/train.SHOWN_VERSION; a test checks it, the web code doesn't import
# model/). To switch back to the v3 trees: set SHOWN_VERSION to TREES_V3_AVAIL, run train. To
# switch back to v1: set this to "two_part_v1_avail", SHOWN_VERSION to "trees_v1_avail", run train.
IF_PLAYS_VERSION = "two_part_v3_avail"


def news_marks(
    conn: psycopg.Connection, season: str, now: datetime | None = None
) -> dict[str, dict[str, str]]:
    """Marks next to a name, from the newest snapshot (task 009): {opta_code: {...}}, only for
    players that have one.

    "out" / "out_short": 'out until 16 Jan · misses GW19-20' (or without the second part), for a
    dated flag whose date is still ahead of `now`; the gameweeks are those of his current club's
    unplayed fixtures kicking off before the date. "yc" / "yc_tip": one yellow from a ban.
    Yellows are this season's player_gw sum (league matches only); the club's matches played are
    its finished league fixtures. {} without a snapshot.
    """
    ts = latest_snapshot_ts(conn, season)
    if ts is None:
        return {}
    now = now or datetime.now(timezone.utc)
    club = {r["opta_code"]: r["fpl_team_id"] for r in conn.execute(
        "SELECT opta_code, fpl_team_id FROM season_players WHERE season = %s", (season,))}
    # Unplayed = kicks off after the snapshot, in the same text format as stored.
    snap = news_text.as_utc(ts).strftime("%Y-%m-%dT%H:%M:%SZ")
    ahead: dict[int, list[dict[str, Any]]] = {}
    played: dict[int, int] = {}
    for f in conn.execute(
        "SELECT gameweek, kickoff_utc, team_h, team_a, finished FROM fixtures WHERE season = %s",
        (season,),
    ):
        for t in (f["team_h"], f["team_a"]):
            if f["finished"] == 1:
                played[t] = played.get(t, 0) + 1
            elif f["kickoff_utc"] and f["kickoff_utc"] > snap:
                ahead.setdefault(t, []).append(dict(f))
    yellows = {r["opta_code"]: r["n"] for r in conn.execute(
        "SELECT opta_code, SUM(yellow_cards) AS n FROM player_gw WHERE season = %s "
        "GROUP BY opta_code", (season,))}
    marks: dict[str, dict[str, str]] = {}
    for r in conn.execute(
        "SELECT opta_code, news FROM player_snapshots WHERE season = %s AND snapshot_ts = %s",
        (season, ts),
    ):
        code, m = r["opta_code"], {}
        until = news_text.out_until(r["news"], ts)
        if until is not None and until > now:
            missed = news_text.missed_gameweeks(until, ahead.get(club.get(code), []))
            m["out"] = news_text.out_label(until, missed)
            m["out_short"] = news_text.out_label(until, missed, short=True)
        n = yellows.get(code)
        if n is not None and code in club:
            risk = news_text.yellow_risk(int(n), played.get(club[code], 0))
            if risk:
                m["yc"] = int(n)
                m["yc_tip"] = news_text.yellow_tip(int(n), risk)
        if m:
            marks[code] = m
    return marks


def _has_column(conn: psycopg.Connection, table: str, column: str) -> bool:
    """Like _has_table: a database not rebuilt since task 010 lacks the column."""
    return db.has_column(conn, table, column)


def if_plays_by_gw(
    conn: psycopg.Connection, season: str, decision_gw: int
) -> dict[tuple[str, int], float]:
    """{(opta_code, gameweek): expected points if he plays} from the two-part
    model at the same deadline as the shown prediction. Missing entries (no
    two-part row, a blank gameweek, an old database) mean "show a dash"."""
    if not (_has_table(conn, "predictions_gw")
            and _has_column(conn, "predictions_gw", "pred_points_if_plays")):
        return {}
    return {(r[0], r[1]): r[2] for r in conn.execute(
        "SELECT opta_code, gameweek, pred_points_if_plays FROM predictions_gw "
        "WHERE season = %s AND decision_gw = %s AND model_version = %s "
        "AND pred_points_if_plays IS NOT NULL",
        (season, decision_gw, IF_PLAYS_VERSION))}


def model_versions(conn: psycopg.Connection, season: str) -> list[dict[str, Any]]:
    """Every model that has predictions this season, newest first."""
    if not _has_table(conn, "predictions"):
        return []
    return _rows(
        conn.execute(
            """
            SELECT model_version, MAX(created_at) AS created_at, MAX(decision_gw) AS decision_gw
            FROM predictions WHERE season = %s
            GROUP BY model_version ORDER BY created_at DESC
            """,
            (season,),
        )
    )


def live_predictions(
    conn: psycopg.Connection, season: str, model_version: str | None = None
) -> dict[str, Any] | None:
    """Which predictions to show: the newest model, at its latest decision_gw.

    Several model_versions coexist on purpose (the baseline stays around to
    compare against), so "current" means the one created most recently, and
    "live" means its highest decision_gw. Returns None until the model has
    written anything -- the page then says "no predictions yet".
    """
    if not _has_table(conn, "predictions_gw") or not _has_table(conn, "predictions"):
        return None
    if model_version:
        # A specific model was asked for (the dropdown on /predictions).
        chosen = [m for m in model_versions(conn, season) if m["model_version"] == model_version]
        if chosen:
            return dict(chosen[0])
    row = conn.execute(
        """
        SELECT model_version, MAX(created_at) AS created_at
        FROM predictions WHERE season = %s
        GROUP BY model_version ORDER BY created_at DESC LIMIT 1
        """,
        (season,),
    ).fetchone()
    if row is None:
        return None
    decision_gw = conn.execute(
        "SELECT MAX(decision_gw) FROM predictions WHERE season = %s AND model_version = %s",
        (season, row["model_version"]),
    ).fetchone()[0]
    return {"model_version": row["model_version"], "created_at": row["created_at"],
            "decision_gw": decision_gw}


def player_predictions(
    conn: psycopg.Connection, opta_code: str, season: str, pred: dict[str, Any]
) -> list[dict[str, Any]]:
    """The player's predicted points for each of the next gameweeks (horizon 0-2).

    n_fixtures says why a number is high or zero: 2 is a double gameweek,
    0 a blank one (pred_points 0.0, no match to score in).
    """
    rows = _rows(
        conn.execute(
            """
            SELECT gameweek, pred_points, n_fixtures
            FROM predictions_gw
            WHERE season = %s AND opta_code = %s AND decision_gw = %s AND model_version = %s
            ORDER BY gameweek
            """,
            (season, opta_code, pred["decision_gw"], pred["model_version"]),
        )
    )
    s = if_plays_by_gw(conn, season, pred["decision_gw"])
    for r in rows:
        r["if_plays"] = s.get((opta_code, r["gameweek"]))
    return rows


# --- home page ----------------------------------------------------------------

def site_stats(conn: psycopg.Connection, season: str) -> dict[str, Any]:
    """The headline numbers on the home page: how much data there is, how fresh."""
    row = conn.execute(
        """
        SELECT
          (SELECT COUNT(*) FROM player_snapshots
            WHERE snapshot_ts = (SELECT MAX(snapshot_ts) FROM player_snapshots
                                 WHERE season = %(season)s))             AS players,
          (SELECT COUNT(*) FROM player_gw)                           AS matches,
          (SELECT COUNT(DISTINCT season) FROM player_gw)             AS seasons,
          (SELECT COUNT(DISTINCT snapshot_ts) FROM player_snapshots) AS snapshots,
          (SELECT MAX(snapshot_ts) FROM player_snapshots)            AS last_snapshot
        """,
        {"season": season},
    ).fetchone()
    return dict(row)


def in_form(conn: psycopg.Connection, season: str, limit: int = 5) -> list[dict[str, Any]]:
    """Top players by FPL's `form` (average points over the last 30 days)."""
    return latest_players(conn, season, sort="form")[:limit]


def latest_news(conn: psycopg.Connection, season: str, limit: int = 6) -> list[dict[str, Any]]:
    """The most recent injury/suspension news from the latest snapshot.

    news_added is when FPL posted the note, so this is "what changed lately",
    not just "who is injured" (that list is long and mostly stale).
    """
    return _rows(
        conn.execute(
            """
            SELECT s.opta_code, p.web_name, t.short_name AS team, s.status, s.news,
                   s.news_added, s.chance_of_playing_next_round
            FROM player_snapshots s
            JOIN players p ON p.opta_code = s.opta_code
            LEFT JOIN season_players sp ON sp.opta_code = s.opta_code AND sp.season = %(season)s
            LEFT JOIN teams t ON t.season = %(season)s
                             AND t.fpl_team_id = COALESCE(sp.fpl_team_id, p.fpl_team_id)
            WHERE s.snapshot_ts = (SELECT MAX(snapshot_ts) FROM player_snapshots
                                   WHERE season = %(season)s)
              AND s.news IS NOT NULL AND s.news != ''
            ORDER BY s.news_added DESC NULLS LAST
            LIMIT %(limit)s
            """,
            {"season": season, "limit": limit},
        )
    )


def predictions_table(
    conn: psycopg.Connection, season: str, pred: dict[str, Any], pos: str | None = None
) -> dict[str, Any]:
    """Players x the next three gameweeks, for one model at its live decision_gw.

    The database holds one row per player per gameweek (predictions_gw); the
    page wants one row per player with a column per gameweek. That reshaping
    ("pivot") is done here in Python: simpler to read than the SQL version,
    and ~700 players is nothing.

    Totals are summed at full precision; only the template rounds, per the
    contract.
    """
    dgw = pred["decision_gw"]
    gws = [dgw, dgw + 1, dgw + 2]
    params: dict[str, Any] = {"season": season, "dgw": dgw, "mv": pred["model_version"]}
    pos_filter = ""
    if pos in POSITIONS:
        pos_filter = "AND COALESCE(sp.position, p.position) = %(pos)s"
        params["pos"] = pos
    cur = conn.execute(
        f"""
        SELECT pg.opta_code, pg.gameweek, pg.pred_points, pg.n_fixtures,
               p.web_name, COALESCE(sp.position, p.position) AS position,
               t.short_name AS team, s.now_cost / 10.0 AS price
        FROM predictions_gw pg
        JOIN players p ON p.opta_code = pg.opta_code
        LEFT JOIN season_players sp ON sp.opta_code = pg.opta_code AND sp.season = %(season)s
        LEFT JOIN teams t ON t.season = %(season)s
                         AND t.fpl_team_id = COALESCE(sp.fpl_team_id, p.fpl_team_id)
        LEFT JOIN player_snapshots s
               ON s.opta_code = pg.opta_code
              AND s.snapshot_ts = (SELECT MAX(snapshot_ts) FROM player_snapshots
                                   WHERE season = %(season)s)
        WHERE pg.season = %(season)s AND pg.decision_gw = %(dgw)s AND pg.model_version = %(mv)s
          {pos_filter}
        """,
        params,
    )
    s_by_gw = if_plays_by_gw(conn, season, dgw)
    players: dict[str, dict[str, Any]] = {}
    for r in cur.fetchall():
        row = players.setdefault(r["opta_code"], {
            "opta_code": r["opta_code"], "web_name": r["web_name"], "position": r["position"],
            "team": r["team"], "price": r["price"], "cells": {gw: None for gw in gws},
        })
        if r["gameweek"] in row["cells"]:
            row["cells"][r["gameweek"]] = {
                "pred": r["pred_points"], "n": r["n_fixtures"],
                "if_plays": s_by_gw.get((r["opta_code"], r["gameweek"]))}

    out = []
    for row in players.values():
        cells = [row["cells"][gw] for gw in gws]
        row["cells"] = cells
        row["total"] = sum(c["pred"] for c in cells if c)
        # Points per £m over the three gameweeks: the number a transfer turns on.
        row["per_m"] = row["total"] / row["price"] if row["price"] else None
        out.append(row)
    return {"gameweeks": gws, "rows": out}


# --- my team (CLAUDE.md, "Contract: entry") -----------------------------------

def my_team(
    conn: psycopg.Connection,
    season: str,
    pred: dict[str, Any] | None,
    entry_id: int | None = None,
) -> dict[str, Any] | None:
    """A manager's latest squad: the 15 picks, each with price, status, points
    and predictions, plus the gameweek summary (bank, value, rank...).

    "Latest" is the newest gameweek with picks. FPL only reveals a team's picks
    after that gameweek's deadline, so transfers made since then are invisible
    here until the next deadline passes. The page says so.

    Returns None until the server has fetched a team (tables absent or empty).
    """
    if not (_has_table(conn, "entry_picks") and _has_table(conn, "entry_gw")):
        return None
    where, params = "season = %(season)s", {"season": season}
    if entry_id is not None:
        where += " AND entry_id = %(entry)s"
        params["entry"] = entry_id
    latest = conn.execute(
        f"SELECT entry_id, MAX(gameweek) AS gw FROM entry_picks WHERE {where} "
        "GROUP BY entry_id ORDER BY gw DESC, entry_id LIMIT 1",
        params,
    ).fetchone()
    if latest is None:
        return None
    entry_id, gw = latest["entry_id"], latest["gw"]

    q = {"season": season, "entry": entry_id, "gw": gw,
         "dgw": pred["decision_gw"] if pred else None,
         "mv": pred["model_version"] if pred else None}
    if pred:
        pred_cols = """
                   (SELECT pg.pred_points FROM predictions_gw pg
                     WHERE pg.season = %(season)s AND pg.opta_code = ep.opta_code
                       AND pg.decision_gw = %(dgw)s AND pg.model_version = %(mv)s
                       AND pg.gameweek = %(dgw)s)                         AS pred_next"""
    else:
        # predictions_gw may not exist (yet, or mid-rebuild); naming it in the
        # SQL would fail the whole query, so leave it out entirely.
        pred_cols = "NULL AS pred_next"
    if _has_table(conn, "entry_auto_subs"):
        # Joined on the element id, not opta_code: within one season and
        # gameweek it's stable, and it's never NULL (opta_code can be).
        sub_cols = """
                   (EXISTS (SELECT 1 FROM entry_auto_subs a
                            WHERE a.season = %(season)s AND a.entry_id = %(entry)s AND a.gameweek = %(gw)s
                              AND a.element_in = ep.fpl_element_id))::int  AS sub_in,
                   (EXISTS (SELECT 1 FROM entry_auto_subs a
                            WHERE a.season = %(season)s AND a.entry_id = %(entry)s AND a.gameweek = %(gw)s
                              AND a.element_out = ep.fpl_element_id))::int AS sub_out,"""
    else:
        # Older databases (before auto subs were stored): nobody was subbed.
        sub_cols = "0 AS sub_in, 0 AS sub_out,"
    picks = _rows(
        conn.execute(
            f"""
            SELECT ep.slot, ep.multiplier, ep.is_captain, ep.is_vice_captain,{sub_cols}
                   ep.opta_code, ep.fpl_element_id,
                   -- LEFT JOIN + fallback: if the server couldn't map FPL's
                   -- element id to an opta_code (a brand-new signing), the
                   -- pick still shows instead of silently leaving a hole.
                   COALESCE(p.web_name, '#' || ep.fpl_element_id) AS web_name,
                   COALESCE(sp.position, p.position) AS position,
                   t.short_name AS team,
                   s.now_cost / 10.0 AS price, s.status, s.news,
                   s.chance_of_playing_next_round,
                   -- Points in that gameweek, summed over a double gameweek.
                   (SELECT SUM(g.total_points) FROM player_gw g
                     WHERE g.season = %(season)s AND g.gameweek = %(gw)s
                       AND g.opta_code = ep.opta_code)                 AS gw_points,
                   {pred_cols}
            FROM entry_picks ep
            LEFT JOIN players p ON p.opta_code = ep.opta_code
            LEFT JOIN season_players sp ON sp.opta_code = ep.opta_code AND sp.season = %(season)s
            LEFT JOIN teams t ON t.season = %(season)s
                             AND t.fpl_team_id = COALESCE(sp.fpl_team_id, p.fpl_team_id)
            LEFT JOIN player_snapshots s
                   ON s.opta_code = ep.opta_code
                  AND s.snapshot_ts = (SELECT MAX(snapshot_ts) FROM player_snapshots
                                       WHERE season = %(season)s)
            WHERE ep.season = %(season)s AND ep.entry_id = %(entry)s AND ep.gameweek = %(gw)s
            ORDER BY ep.slot
            """,
            q,
        )
    )
    summary = conn.execute(
        "SELECT * FROM entry_gw WHERE season = %s AND entry_id = %s AND gameweek = %s",
        (season, entry_id, gw),
    ).fetchone()

    # Is that gameweek still being played? Picks appear right after the
    # deadline, long before the matches finish, so the newest gameweek is often
    # "live": its points are partial (or 0) and must not read as final.
    live = conn.execute(
        "SELECT (EXISTS (SELECT 1 FROM fixtures WHERE season = %s AND gameweek = %s AND finished = 0))::int",
        (season, gw),
    ).fetchone()[0] == 1
    previous = conn.execute(
        "SELECT gameweek, points FROM entry_gw WHERE season = %s AND entry_id = %s AND gameweek < %s "
        "ORDER BY gameweek DESC LIMIT 1",
        (season, entry_id, gw),
    ).fetchone()

    xi = [p for p in picks if p["slot"] <= 11]
    bench = [p for p in picks if p["slot"] > 11]
    # The pitch draws the XI in rows by position, goalkeeper at the back.
    lines = [[p for p in xi if p["position"] == pos] for pos in POSITIONS]
    unplaced = [p for p in xi if p["position"] not in POSITIONS]
    if unplaced:
        lines.append(unplaced)

    # Expected points next GW if this XI and captain stay as they are: the
    # captain's prediction counts double (or triple), exactly as FPL scores it.
    expected_next = None
    if pred and any(p["pred_next"] is not None for p in xi):
        expected_next = sum((p["pred_next"] or 0) * max(p["multiplier"], 1) for p in xi)

    return {
        "entry_id": entry_id, "gameweek": gw, "live": live,
        "previous": dict(previous) if previous else None,
        "summary": dict(summary) if summary else {},
        "lines": lines, "bench": bench, "picks": picks,
        "expected_next": expected_next,
    }


# --- stats page ---------------------------------------------------------------

def squad_codes(conn: psycopg.Connection, season: str) -> set[str]:
    """opta_codes of the newest stored squad (the same team /team shows), or an
    empty set if no team has been fetched. Unmapped picks have no code and
    simply can't be highlighted."""
    if not _has_table(conn, "entry_picks"):
        return set()
    return {r[0] for r in conn.execute(
        """
        SELECT opta_code FROM entry_picks
        WHERE season = %(s)s AND opta_code IS NOT NULL
          AND (entry_id, gameweek) = (SELECT entry_id, MAX(gameweek) FROM entry_picks
                                      WHERE season = %(s)s GROUP BY entry_id
                                      ORDER BY MAX(gameweek) DESC, entry_id LIMIT 1)
        """, {"s": season})}

def stat_seasons(conn: psycopg.Connection) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT DISTINCT season FROM player_gw ORDER BY season DESC").fetchall()]


# How many of a club's latest matches decide whether a player "plays now".
# 5: long enough that one rest day doesn't define him, short enough that a
# month out injured is forgotten once he's back; and the same 5 as the
# fixtures shown ahead.
RECENT_MATCHES = 5


def season_totals(
    conn: psycopg.Connection, season: str, pos: str | None = None
) -> list[dict[str, Any]]:
    """One row per player for a whole season: minutes, points, G+A, xGI, price.

    `available` is how many minutes the player *could* have played: 90 for
    every match row FPL lists for him. FPL lists a row for each of his club's
    matches, played or not, so this handles double gameweeks and mid-season
    transfers without needing the club's fixture list.

    Price is the one at his latest match that season (player_gw.value), so a
    past season shows end-of-season prices and every season is measured the
    same way.

    `recent_minutes` / `recent_available`: the same over his club's last
    RECENT_MATCHES matches, because "does he play *now*?" is what a transfer
    depends on (a player back from injury and starting every week shouldn't
    look like a part-timer because of the matches he missed in September).
    A match is left out of `recent_available` when he didn't play AND the
    last snapshot in the 3 days before kickoff had him flagged out (injured,
    suspended, unavailable, not in squad): missing a match injured isn't
    rotation. Where there's no such snapshot (early this season, every past
    season) the match counts as normal; this gets more accurate as the
    4-hourly snapshots accumulate.

    `status` / `news` / `chance`: his state in the season's latest snapshot,
    so lists can leave out (and say so) players who are out right now. NULL
    for past seasons, which have no snapshots. `now_price` and `owned` come
    from the same snapshot (current price in £m, ownership %); `price` stays
    the price at his last match, which z and the Stats page depend on.
    """
    params: dict[str, Any] = {"season": season, "recent": RECENT_MATCHES}
    pos_filter = ""
    if pos in POSITIONS:
        pos_filter = "WHERE COALESCE(sp.position, p.position) = %(pos)s"
        params["pos"] = pos
    return _rows(
        conn.execute(
            f"""
            WITH agg AS (
                SELECT opta_code,
                       SUM(minutes)                     AS minutes,
                       COUNT(*) * 90                    AS available,
                       SUM(starts)                      AS starts,
                       SUM(total_points)                AS points,
                       SUM(goals_scored)                AS goals,
                       SUM(assists)                     AS assists,
                       SUM(expected_goal_involvements)  AS xgi
                FROM player_gw WHERE season = %(season)s
                GROUP BY opta_code
            ),
            recent AS (
                SELECT g.opta_code, g.minutes,
                       ROW_NUMBER() OVER (PARTITION BY g.opta_code
                                          ORDER BY g.kickoff_utc DESC NULLS LAST) AS rn,
                       (SELECT s.status FROM player_snapshots s
                         WHERE s.opta_code = g.opta_code
                           AND s.snapshot_ts < g.kickoff_utc
                           -- Same text format up to the seconds, so the string
                           -- comparison is a time comparison; a flag older
                           -- than 3 days says nothing about this match.
                           AND s.snapshot_ts >= to_char(
                                 (g.kickoff_utc::timestamptz - interval '3 days') AT TIME ZONE 'UTC',
                                 'YYYY-MM-DD"T"HH24:MI:SS')
                         ORDER BY s.snapshot_ts DESC LIMIT 1) AS status_before
                FROM player_gw g WHERE g.season = %(season)s
            ),
            recent_agg AS (
                SELECT opta_code,
                       SUM(minutes) AS recent_minutes,
                       90 * SUM(CASE WHEN minutes = 0 AND status_before IN ('i', 's', 'u', 'n')
                                     THEN 0 ELSE 1 END) AS recent_available,
                       SUM(CASE WHEN minutes = 0 AND status_before IN ('i', 's', 'u', 'n')
                                THEN 1 ELSE 0 END) AS recent_flagged_out
                FROM recent WHERE rn <= %(recent)s
                GROUP BY opta_code
            ),
            now_status AS (
                SELECT opta_code, status, news, chance_of_playing_next_round AS chance,
                       now_cost / 10.0 AS now_price, selected_by_percent AS owned
                FROM player_snapshots
                WHERE snapshot_ts = (SELECT MAX(snapshot_ts) FROM player_snapshots
                                     WHERE season = %(season)s)
            ),
            last_price AS (
                SELECT opta_code, value / 10.0 AS price,
                       ROW_NUMBER() OVER (PARTITION BY opta_code
                                          ORDER BY gameweek DESC, kickoff_utc DESC NULLS LAST) AS rn
                FROM player_gw WHERE season = %(season)s
            )
            SELECT agg.*, lp.price, p.web_name,
                   ra.recent_minutes, ra.recent_available, ra.recent_flagged_out,
                   ns.status, ns.news, ns.chance, ns.now_price, ns.owned,
                   COALESCE(sp.position, p.position) AS position,
                   t.short_name AS team
            FROM agg
            JOIN players p ON p.opta_code = agg.opta_code
            LEFT JOIN last_price lp ON lp.opta_code = agg.opta_code AND lp.rn = 1
            LEFT JOIN recent_agg ra ON ra.opta_code = agg.opta_code
            LEFT JOIN now_status ns ON ns.opta_code = agg.opta_code
            LEFT JOIN season_players sp ON sp.opta_code = agg.opta_code AND sp.season = %(season)s
            LEFT JOIN teams t ON t.season = %(season)s AND t.fpl_team_id = sp.fpl_team_id
            {pos_filter}
            """,
            params,
        )
    )


def risers_input(conn: psycopg.Connection, season: str) -> list[dict[str, Any]]:
    """Per player, one dict (min, pts, xgi, g, a, xgc, cs) for every finished
    match of his current club this season, oldest first, plus price and market
    columns. g = goals, a = assists, xgc = expected goals conceded while he was
    on the pitch, cs = actual clean sheet.

    Built from the club's fixtures, not the player's own rows, so a match he
    didn't play still appears (as zeros) and counts against his minutes share.
    Market columns come from the latest snapshot: price, price change this
    gameweek, and net transfers (in minus out) this gameweek.
    """
    info = {
        r["opta_code"]: dict(r)
        for r in conn.execute(
            """
            SELECT sp.opta_code, sp.fpl_team_id, p.web_name AS name,
                   COALESCE(sp.position, p.position) AS pos, t.short_name AS team,
                   s.now_cost / 10.0 AS price, s.cost_change_event,
                   s.transfers_in_event - s.transfers_out_event AS net_transfers
            FROM season_players sp
            JOIN players p ON p.opta_code = sp.opta_code
            LEFT JOIN teams t ON t.season = sp.season AND t.fpl_team_id = sp.fpl_team_id
            LEFT JOIN player_snapshots s ON s.opta_code = sp.opta_code
                 AND s.snapshot_ts = (SELECT MAX(snapshot_ts) FROM player_snapshots
                                      WHERE season = %(season)s)
            WHERE sp.season = %(season)s
            """,
            {"season": season},
        )
    }
    club_matches: dict[int, list[tuple[int, int]]] = {}
    for r in conn.execute(
        """
        SELECT f.fpl_fixture_id, f.gameweek, f.team_h, f.team_a FROM fixtures f
        WHERE f.season = %s AND f.finished = 1 AND f.kickoff_utc IS NOT NULL
          -- Settled, not just finished: fixtures refresh at every snapshot but player stats
          -- only daily, and until they arrive every player has a 0-minute row. Counting
          -- that match would show everyone as having missed it.
          AND EXISTS (SELECT 1 FROM player_gw g
                      WHERE g.season = f.season AND g.fpl_fixture_id = f.fpl_fixture_id
                      GROUP BY g.season, g.fpl_fixture_id HAVING SUM(g.minutes) > 0)
        ORDER BY f.kickoff_utc, f.fpl_fixture_id
        """,
        (season,),
    ):
        club_matches.setdefault(r["team_h"], []).append((r["fpl_fixture_id"], r["gameweek"]))
        club_matches.setdefault(r["team_a"], []).append((r["fpl_fixture_id"], r["gameweek"]))
    played: dict[tuple[str, int], dict] = {
        (r["opta_code"], r["fpl_fixture_id"]): {
            "min": r["minutes"] or 0, "pts": r["total_points"] or 0,
            "xgi": r["expected_goal_involvements"] or 0.0,
            "g": r["goals_scored"] or 0, "a": r["assists"] or 0,
            "xgc": r["expected_goals_conceded"] or 0.0, "cs": r["clean_sheets"] or 0}
        for r in conn.execute(
            """SELECT opta_code, fpl_fixture_id, minutes, total_points,
                      expected_goal_involvements, goals_scored, assists,
                      expected_goals_conceded, clean_sheets
               FROM player_gw WHERE season = %s""",
            (season,),
        )
    }
    # FPL's flag before each gameweek's deadline, same rule as
    # model/availability.py (not imported: web stays independent of model/):
    # a snapshot with gameweek = t-1 was taken before GW t's deadline, so the
    # newest snapshot of gameweek t-1 is what anyone deciding for GW t saw.
    status_before: dict[tuple[str, int], str | None] = {
        (r["opta_code"], r["gameweek"] + 1): r["status"]
        for r in conn.execute(
            """
            WITH latest AS (
                SELECT gameweek, MAX(snapshot_ts) AS snapshot_ts FROM player_snapshots
                WHERE season = %(season)s AND gameweek IS NOT NULL GROUP BY gameweek
            )
            SELECT s.opta_code, s.gameweek, s.status FROM player_snapshots s
            JOIN latest l ON l.gameweek = s.gameweek AND l.snapshot_ts = s.snapshot_ts
            WHERE s.season = %(season)s
            """,
            {"season": season},
        )
    }
    out = []
    for code, p in info.items():
        matches = []
        for fid, gw in club_matches.get(p.pop("fpl_team_id"), []):
            m = played.get((code, fid)) or {
                "min": 0, "pts": 0, "xgi": 0.0, "g": 0, "a": 0, "xgc": 0.0, "cs": 0}
            if m["min"] == 0:   # missed (no row, or a 0-minute row): add FPL's flag then
                m = {**m, "status": status_before.get((code, gw))}
            matches.append(m)
        out.append({**p, "code": code, "matches": matches})
    return out


def clean_sheet_kappa(conn: psycopg.Connection, season: str) -> float:
    """kappa = actual clean sheets / sum of exp(-xGC), over every DEF and GKP
    full match (60+ minutes) this season so far. exp(-xGC) is the Poisson
    chance of conceding nothing and runs higher than reality; kappa rescales
    it to the real clean-sheet rate. 1.0 when there is no data."""
    cs = expected = 0.0
    for r in conn.execute(
        """
        SELECT g.clean_sheets, g.expected_goals_conceded AS xgc
        FROM player_gw g
        JOIN season_players sp ON sp.season = g.season AND sp.opta_code = g.opta_code
        JOIN players p ON p.opta_code = g.opta_code
        WHERE g.season = %s AND g.minutes >= 60
          AND COALESCE(sp.position, p.position) IN ('DEF', 'GKP')
        """,
        (season,),
    ):
        cs += r["clean_sheets"] or 0
        expected += math.exp(-(r["xgc"] or 0.0))
    return cs / expected if expected > 0 else 1.0
