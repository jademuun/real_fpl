"""The FPL API.

Not a scraper. fantasy.premierleague.com serves the site's own JSON from
/api/ with no authentication and no HTML parsing required -- it is the same data
the website itself renders from. That makes it stable in a way an HTML scraper
never is: a CSS class change breaks a scraper, but not this.

Four endpoints matter:
    bootstrap-static/         everything about every player, right now
    fixtures/                 all 380 fixtures, with results and difficulty
    element-summary/{id}/     one player's per-match history + past seasons
    event/{gw}/live/          every player's stats for one gameweek
"""

from __future__ import annotations

import gzip
import json
import logging
import psycopg
from datetime import datetime, timezone
from typing import Any, Callable

from ..config import PROJECT_ROOT, load_config
from ..db import append, upsert
from ..http import fpl_fetcher
from ..transform import entry, matches, players

log = logging.getLogger(__name__)


def _url(endpoint: str, **kwargs: Any) -> str:
    cfg = load_config()["fpl"]
    return cfg["base_url"] + cfg["endpoints"][endpoint].format(**kwargs)


def fetch_bootstrap(conn: psycopg.Connection) -> tuple[dict[str, Any], str | None]:
    """The bootstrap, and the `raw_fetches.fetched_at` it was recorded under (None if nothing
    was recorded). Derived rows key on that exact value, never on a later lookup or now()."""
    fetcher = fpl_fetcher(conn)
    bootstrap = fetcher.get_json(_url("bootstrap"), label="bootstrap-static")
    return bootstrap, fetcher.last_fetched_at


def ingest_snapshot(conn: psycopg.Connection, bootstrap: dict[str, Any] | None = None,
                    fetched_at: str | None = None) -> dict:
    """One request. Records the player list and the current point-in-time state.

    Cheap enough to run on a schedule, and the only way to build a price and
    injury history -- the API will not tell you tomorrow what it said today.
    """
    season = load_config()["current_season"]
    if bootstrap is None:
        bootstrap, fetched_at = fetch_bootstrap(conn)

    snapshot_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")

    n_teams = upsert(conn, "teams", players.teams_rows(bootstrap, season),
                     key=("season", "fpl_team_id"))
    n_players = upsert(conn, "players", players.players_rows(bootstrap),
                       key=("opta_code",))
    upsert(conn, "season_players", players.season_players_rows(bootstrap, season),
           key=("season", "opta_code"))
    n_snaps = append(conn, "player_snapshots",
                     players.snapshot_rows(bootstrap, season, snapshot_ts))

    # Deliberately AFTER the append, which has committed: the snapshot is the one thing that
    # can't be fetched again, so nothing new may run before it or be able to undo it. And a
    # failure here (a database error included) must not abort the run either: the deadlines
    # arrive again with the next snapshot, so warn, roll back, and carry on.
    try:
        n_deadlines = upsert(conn, "gameweeks", players.gameweeks_rows(bootstrap, season),
                             key=("season", "gameweek"))
    except Exception as exc:  # noqa: BLE001
        conn.rollback()
        log.warning("gameweek deadlines not stored: %s", exc)
        n_deadlines = 0

    # Same rule: after the append, and a failure only warns. The key is the fetched_at the
    # caller got with THIS bootstrap; without it we skip rather than guess, because a wrong key
    # would overwrite another fetch's rows with today's roles. `reparse-set-pieces` fills them.
    n_set_pieces = 0
    if fetched_at is None:
        log.warning("set-piece orders not stored: no fetched_at for this bootstrap")
    else:
        try:
            n_set_pieces = upsert(conn, "set_piece_orders",
                                  players.set_piece_rows(bootstrap, season, fetched_at),
                                  key=("fetched_at", "opta_code"))
        except Exception as exc:  # noqa: BLE001
            conn.rollback()
            log.warning("set-piece orders not stored: %s", exc)
            n_set_pieces = 0

    return {
        "teams": n_teams,
        "players": n_players,
        "snapshots": n_snaps,
        "deadlines": n_deadlines,
        "set_pieces": n_set_pieces,
        "snapshot_ts": snapshot_ts,
        "gameweek": players.current_gameweek(bootstrap),
    }


def ingest_fixtures(conn: psycopg.Connection) -> int:
    season = load_config()["current_season"]
    fetcher = fpl_fetcher(conn)
    data = fetcher.get_json(_url("fixtures"), label="fixtures")
    return upsert(conn, "fixtures", players.fixtures_rows(data, season),
                  key=("season", "fpl_fixture_id"))


def ingest_player_histories(
    conn: psycopg.Connection,
    bootstrap: dict[str, Any] | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    """One request per player -- ~656 of them, rate limited.

    This is the expensive command. It is resumable by construction: every write
    is an upsert on a natural key, so an interrupted run is fixed by running it
    again, not by cleaning up first.
    """
    season = load_config()["current_season"]
    if bootstrap is None:
        bootstrap, _ = fetch_bootstrap(conn)

    fetcher = fpl_fetcher(conn)
    roster = [
        (e["id"], e["opta_code"], e.get("web_name", "?"))
        for e in bootstrap["elements"]
        if e.get("opta_code")
    ]

    total_gw = total_season = 0
    failures: list[tuple[int, str]] = []

    for i, (element_id, opta_code, name) in enumerate(roster, start=1):
        if progress:
            progress(i, len(roster), name)
        try:
            summary = fetcher.get_json(
                _url("element_summary", element_id=element_id),
                label="element-summary",
            )
        except Exception as exc:  # noqa: BLE001 - one bad player must not end the run
            log.warning("element-summary failed for %s (%s): %s", name, element_id, exc)
            failures.append((element_id, str(exc)))
            # The fetch records itself in raw_fetches on this connection; if that was the
            # failure, the transaction is dead and the next player would fail too.
            conn.rollback()
            continue

        total_gw += upsert(
            conn, "player_gw",
            matches.player_gw_rows(summary, opta_code, season),
            key=("season", "gameweek", "opta_code", "fpl_fixture_id"),
        )
        total_season += upsert(
            conn, "player_season",
            matches.player_season_rows(summary, opta_code),
            key=("season", "opta_code"),
        )

    return {
        "players_fetched": len(roster) - len(failures),
        "player_gw_rows": total_gw,
        "player_season_rows": total_season,
        "failures": failures,
    }


def ingest_entry(conn: psycopg.Connection, entry_id: int) -> dict:
    """One manager's team: gameweek history, plus picks for each gameweek not
    yet stored. 1 request + 1 per new gameweek (about 3 a run once caught up).

    Picks are only public once a gameweek's deadline has passed, and the 15
    players don't change after it, so a stored gameweek isn't fetched again --
    except the latest two, re-fetched each run. The reason is automatic subs:
    FPL fills them in only once a gameweek has *finished*, days after its
    picks first appear. The latest gameweek is usually still being played; the
    one before it may have finished only since the last run (a midweek
    turnaround can put the next deadline hours after the last match).
    Runs after ingest_snapshot, so season_players already maps this season's
    element ids to opta_code.
    """
    season = load_config()["current_season"]
    fetcher = fpl_fetcher(conn)
    history = fetcher.get_json(_url("entry_history", entry_id=entry_id), label="entry-history")
    gw_rows = entry.entry_gw_rows(history, season, entry_id)
    upsert(conn, "entry_gw", gw_rows, key=("season", "entry_id", "gameweek"))

    have = {r[0] for r in conn.execute(
        "SELECT DISTINCT gameweek FROM entry_picks WHERE season=%s AND entry_id=%s",
        (season, entry_id))}
    gws = sorted(r["gameweek"] for r in gw_rows)
    todo = sorted({gw for gw in gws if gw not in have} | set(gws[-2:]))

    mapping = _element_mapping(conn, season)
    n_picks = n_subs = unmapped = 0
    for gw in todo:
        picks = fetcher.get_json(_url("entry_picks", entry_id=entry_id, gw=gw), label="entry-picks")
        p, s, u = _store_picks(conn, picks, season, entry_id, gw, mapping)
        n_picks, n_subs, unmapped = n_picks + p, n_subs + s, unmapped + u
    if unmapped:
        log.warning("entry %s: %d picks had no opta_code mapping (stored with NULL)", entry_id, unmapped)
    # Always re-fetched: one small request, and transfers can be added until the
    # next deadline. The response holds the whole season, so upsert is idempotent.
    transfers = fetcher.get_json(_url("entry_transfers", entry_id=entry_id), label="entry-transfers")
    n_transfers = _store_transfers(conn, transfers, season, entry_id, mapping)
    return {"gameweeks": len(gw_rows), "picks_fetched_for": todo, "picks": n_picks,
            "auto_subs": n_subs, "unmapped": unmapped, "transfers": n_transfers}


def _store_transfers(conn, transfers, season, entry_id, mapping) -> int:
    rows = entry.entry_transfers_rows(transfers, season, entry_id, mapping)
    return upsert(conn, "entry_transfers", rows, key=("season", "entry_id", "time", "element_in"))


def _element_mapping(conn: psycopg.Connection, season: str) -> dict[int, str]:
    return {r[0]: r[1] for r in conn.execute(
        "SELECT fpl_element_id, opta_code FROM season_players WHERE season=%s", (season,))}


def _store_picks(conn, picks, season, entry_id, gw, mapping) -> tuple[int, int, int]:
    """Upsert one picks response: the 15 picks and any automatic subs."""
    rows = entry.entry_picks_rows(picks, season, entry_id, gw, mapping)
    subs = entry.entry_auto_subs_rows(picks, season, entry_id, gw, mapping)
    n = upsert(conn, "entry_picks", rows, key=("season", "entry_id", "gameweek", "slot"))
    upsert(conn, "entry_auto_subs", subs, key=("season", "entry_id", "gameweek", "element_out"))
    return n, len(subs), sum(r["opta_code"] is None for r in rows)


def reparse_entry(conn: psycopg.Connection, entry_id: int) -> dict:
    """Re-store every gameweek's picks from the raw archive, no network.

    The raw-first rule (invariant 2) paying off: auto subs were added after
    the first fetches, but the archived responses always contained them. For
    each gameweek the *newest* archived response wins, since an older one may
    predate the end of the gameweek (no subs yet). Safe to re-run: upserts.
    """
    season = load_config()["current_season"]
    mapping = _element_mapping(conn, season)
    fetches = conn.execute(
        "SELECT url, path FROM raw_fetches WHERE url LIKE %s AND http_status = 200 "
        "ORDER BY fetched_at, id",
        (f"%/entry/{entry_id}/event/%/picks/%",),
    ).fetchall()
    newest: dict[int, str] = {}
    for url, path in fetches:
        # .../entry/{id}/event/{gw}/picks/ -> gw
        gw = int(url.rstrip("/").split("/")[-2])
        newest[gw] = path            # ordered by time, so the last one wins
    n_subs = missing = 0
    for gw, path in sorted(newest.items()):
        full = PROJECT_ROOT / path
        if not full.exists():
            missing += 1
            continue
        with gzip.open(full, "rb") as fh:
            picks = json.load(fh)
        n_subs += _store_picks(conn, picks, season, entry_id, gw, mapping)[1]
    # Each transfers response holds the whole season, so the newest one is enough.
    n_transfers = 0
    t_fetches = conn.execute(
        "SELECT path FROM raw_fetches WHERE url LIKE %s AND http_status = 200 "
        "ORDER BY fetched_at DESC, id DESC", (f"%/entry/{entry_id}/transfers/%",)).fetchall()
    if t_fetches:
        full = PROJECT_ROOT / t_fetches[0][0]
        if full.exists():
            with gzip.open(full, "rb") as fh:
                n_transfers = _store_transfers(conn, json.load(fh), season, entry_id, mapping)
        else:
            missing += 1
    conn.commit()
    return {"gameweeks": sorted(newest), "auto_subs": n_subs, "transfers": n_transfers,
            "missing_files": missing}


def reparse_set_pieces(conn: psycopg.Connection, season: str | None = None) -> dict:
    """Fill `set_piece_orders` from every archived bootstrap of a season, no network.

    Each row is keyed on the `raw_fetches.fetched_at` of its file, exactly as the live fetch
    keys it, so re-running (or running after the live path) never duplicates. A bootstrap
    belongs to the season whose first year is the year of its first event's deadline; others
    are skipped. A missing archive file is counted, not fatal.
    """
    season = season or load_config()["current_season"]
    first_year = season[:4]
    fetches = conn.execute(
        "SELECT fetched_at, path FROM raw_fetches WHERE url LIKE %s AND http_status = 200 "
        "ORDER BY fetched_at, id", ("%/bootstrap-static/%",)).fetchall()
    per_gw: dict[int | None, int] = {}
    missing = other_season = 0
    for fetched_at, path in fetches:
        full = PROJECT_ROOT / path
        if not full.exists():
            missing += 1
            continue
        with gzip.open(full, "rb") as fh:
            bootstrap = json.load(fh)
        deadline = (bootstrap.get("events") or [{}])[0].get("deadline_time") or ""
        if deadline[:4] != first_year:
            other_season += 1
            continue
        upsert(conn, "set_piece_orders", players.set_piece_rows(bootstrap, season, fetched_at),
               key=("fetched_at", "opta_code"))
        gw = players.current_gameweek(bootstrap)
        per_gw[gw] = per_gw.get(gw, 0) + 1
    conn.commit()
    return {"season": season, "per_gameweek": per_gw, "missing_files": missing,
            "other_season": other_season}
