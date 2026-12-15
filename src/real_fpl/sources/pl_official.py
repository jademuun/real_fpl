"""The Premier League's own API: European and cup matches, and who played (task 014).

Why this exists: clubs rotate around midweek European and cup games, and FPL's data says
nothing about them. We store the matches of that season's Premier League clubs and, for the
finished ones, who was in the matchday squad and for how many minutes. Facts only; what they
mean for rest and rotation is for a model task to decide.

Run it on the ingestion server only, like every fetch: the laptop's database is a copy.
Every response goes through Fetcher.get_json, so it is archived before it is parsed
(invariant 2).
"""

from __future__ import annotations

import logging
from typing import Any

import psycopg

from ..config import load_config
from ..db import upsert
from ..http import pl_fetcher
from ..transform import cups as t

log = logging.getLogger(__name__)

# The player list ends at its first empty page, before numPages says it does, and a page
# is 100 players. This only stops a misbehaving server from looping us forever.
MAX_PLAYER_PAGES = 100


def _url(endpoint: str, **kwargs: Any) -> str:
    cfg = load_config()["pl_official"]
    return cfg["base_url"] + cfg["endpoints"][endpoint].format(**kwargs)


def club_ids(conn: psycopg.Connection, season: str) -> set[int]:
    """That season's Premier League clubs, by pulse id (teams.pl_team_id)."""
    rows = conn.execute(
        "SELECT pl_team_id FROM teams WHERE season = %s AND pl_team_id IS NOT NULL", (season,)
    ).fetchall()
    return {r[0] for r in rows}


def fill_birth_dates(conn: psycopg.Connection, births: dict[str, str]) -> int:
    """Set players.birth_date from the Premier League, only where it is NULL.

    FPL's own value is never overwritten, and a player who is not in `players` is never
    added (a bare UPDATE can't add one). Returns how many dates were filled.
    """
    if not births:
        return 0
    n = 0
    with conn.cursor() as cur:
        # One statement per player, summing rowcount: executemany's rowcount is a total
        # only in some driver versions, and this is at most a few hundred rows.
        for opta, born in births.items():
            cur.execute(
                "UPDATE players SET birth_date = %s WHERE opta_code = %s AND birth_date IS NULL",
                (born, opta),
            )
            n += cur.rowcount
    conn.commit()
    return n


def _ingest_list(conn, fetcher, season: str, competition: str, cfg: dict, clubs: set[int]) -> int:
    """Store one competition's matches; return how many. Raises on a list we can't trust."""
    params = {
        "comps": cfg["comp"], "compSeasons": cfg["seasons"][season],
        "page": 0, "pageSize": 500, "sort": "asc",
    }
    payload = fetcher.get_json(_url("fixtures"), params, label="cup-fixtures")
    content = t.check_list(payload)  # BadList: store nothing, delete nothing
    rows = t.fixture_rows(content, season, competition, clubs)
    if not rows:
        # A full list without one of our clubs: either none is in this competition (normal,
        # nothing is stored then either) or something is wrong. Deleting "what is no longer
        # listed" would in the second case wipe every upcoming match, so delete nothing.
        return 0
    # "Finished" is final. If a later list calls a finished match anything else, keep ours:
    # a match turned back into "upcoming" could be deleted below, line-ups included.
    finished = {r[0] for r in conn.execute(
        "SELECT pl_fixture_id FROM cup_fixtures WHERE season = %s AND competition = %s AND status = 'C'",
        (season, competition))}
    reopened = [r["pl_fixture_id"] for r in rows
                if r["pl_fixture_id"] in finished and r["status"] != "C"]
    if reopened:
        log.warning("%s %s: finished match(es) %s listed as unfinished; kept as finished",
                    season, competition, reopened)
    upsert(conn, "cup_fixtures", [r for r in rows if r["pl_fixture_id"] not in reopened],
           key=("pl_fixture_id",))

    # Matches that were moved or cancelled disappear from the list. Only unplayed ones are
    # removed: a finished match is history and never goes, whatever the list says today.
    keep = [r["pl_fixture_id"] for r in rows]
    gone = conn.execute(
        "DELETE FROM cup_fixtures WHERE season = %s AND competition = %s AND status <> 'C' "
        "AND pl_fixture_id <> ALL(%s) RETURNING pl_fixture_id",
        (season, competition, keep),
    ).fetchall()
    if gone:
        conn.execute("DELETE FROM cup_player_match WHERE pl_fixture_id = ANY(%s)",
                     ([r[0] for r in gone],))
        log.info("%s %s: removed %d unplayed match(es) no longer listed", season, competition, len(gone))
    conn.commit()
    return len(rows)


def _ingest_matches(conn, fetcher, season: str, clubs: set[int]) -> dict:
    """One detail request for each finished match that has no line-up stored yet."""
    todo = [r[0] for r in conn.execute(
        "SELECT f.pl_fixture_id FROM cup_fixtures f WHERE f.season = %s AND f.status = 'C' "
        "AND NOT EXISTS (SELECT 1 FROM cup_player_match m WHERE m.pl_fixture_id = f.pl_fixture_id) "
        "ORDER BY f.kickoff_utc", (season,))]
    stored = skipped = births_filled = 0
    for fid in todo:
        try:
            match = fetcher.get_json(_url("match", fixture_id=fid), {"altIds": "true"},
                                     label="cup-match")
            rows, births = t.match_rows(match, clubs)
            # Birth dates first: if this fails the match has no rows yet, so it is retried
            # next run and the dates aren't lost. The player rows are the "done" marker.
            births_filled += fill_birth_dates(conn, births)
            upsert(conn, "cup_player_match", rows, key=("pl_fixture_id", "opta_code"))
            stored += 1
        except Exception as exc:  # noqa: BLE001
            # One bad match must never stop the rest. rollback() because after a database
            # error the transaction is dead until one.
            conn.rollback()
            skipped += 1
            log.warning("match %s skipped, will be tried again next run: %s", fid, exc)
    return {"matches": stored, "skipped": skipped, "births_from_matches": births_filled}


def _ingest_player_list(conn, fetcher, season: str) -> int:
    """Birth dates from the Premier League's player list; returns how many were filled."""
    filled = 0
    comp_season = load_config()["pl_official"]["comp_seasons"][season]
    for page in range(MAX_PLAYER_PAGES):
        params = {"compSeasons": comp_season, "altIds": "true", "type": "player",
                  "id": -1, "page": page, "pageSize": 100}
        payload = fetcher.get_json(_url("players"), params, label="cup-players")
        if not payload.get("content"):
            if page == 0:  # the end of the list is an empty page, but not the very first one
                raise t.BadList("the player list is empty")
            break
        filled += fill_birth_dates(conn, t.player_list_births(payload))
    return filled


def ingest_cups(conn: psycopg.Connection, seasons: list[str] | None = None,
                player_list: bool = False, fetcher=None) -> dict:
    """Fetch and store cup matches for each season (default: the current one).

    A competition whose list is empty or short is reported in `problems` and stores nothing;
    the other competitions carry on. `player_list` also reads each season's player list for
    birth dates (about 12 requests), which only the one-off backfill of past seasons needs.
    """
    cfg = load_config()
    seasons = seasons or [cfg["current_season"]]
    out = {"fixtures": 0, "matches": 0, "skipped": 0, "births": 0, "problems": []}
    for season in seasons:
        clubs = club_ids(conn, season)
        if not clubs:
            # No clubs known means no way to tell which matches are ours; asking would be
            # a wasted request and the answer could not be stored anyway. Checked before
            # the fetcher is even built.
            out["problems"].append(f"{season}: no teams stored with a pl_team_id")
            continue
        fetcher = fetcher or pl_fetcher(conn)
        for competition, ccfg in cfg["pl_official"]["cups"].items():
            try:
                out["fixtures"] += _ingest_list(conn, fetcher, season, competition, ccfg, clubs)
            except Exception as exc:  # noqa: BLE001
                conn.rollback()
                out["problems"].append(f"{season} {competition}: {exc}")
        r = _ingest_matches(conn, fetcher, season, clubs)
        out["matches"] += r["matches"]
        out["skipped"] += r["skipped"]
        out["births"] += r["births_from_matches"]
        if player_list:
            try:
                out["births"] += _ingest_player_list(conn, fetcher, season)
            except Exception as exc:  # noqa: BLE001
                conn.rollback()
                out["problems"].append(f"{season} player list: {exc}")
    return out
