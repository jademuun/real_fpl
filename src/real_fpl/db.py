"""Postgres schema and write helpers.

Two kinds of table live here, and the difference matters for the modelling stage:

  Settled facts (player_gw, fixtures, player_season)
      What happened in a match. Upserted, because upstream corrects scores,
      bonus points and xG for a day or two after kickoff.

  Point-in-time state (player_snapshots)
      Price, ownership, form and injury news *as they were known at a moment*.
      Insert-only. The API shows only today's value, so an overwritten snapshot
      is gone for good -- and a model trained on end-of-season prices to predict
      that season's points has quietly learned the future.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import pandas as pd
import psycopg
from psycopg.types.numeric import FloatLoader

from .config import DSN

SCHEMA = """
CREATE TABLE IF NOT EXISTS teams (
    season          TEXT    NOT NULL,
    fpl_team_id     INTEGER NOT NULL,
    pl_team_id      INTEGER,
    opta_id         TEXT,
    name            TEXT    NOT NULL,
    short_name      TEXT,
    strength        INTEGER,
    strength_attack_home  INTEGER,
    strength_attack_away  INTEGER,
    strength_defence_home INTEGER,
    strength_defence_away INTEGER,
    PRIMARY KEY (season, fpl_team_id)
);

-- opta_code is the cross-source join key: FPL exposes it as `opta_code`
-- ("p223094") and the Premier League API as altIds.opta, identically.
CREATE TABLE IF NOT EXISTS players (
    opta_code       TEXT    PRIMARY KEY,
    fpl_element_id  INTEGER,
    pl_player_id    INTEGER,
    fpl_code        INTEGER,
    first_name      TEXT,
    second_name     TEXT,
    web_name        TEXT,
    birth_date      TEXT,
    position        TEXT,
    team_code       INTEGER,
    fpl_team_id     INTEGER
);
CREATE INDEX IF NOT EXISTS idx_players_element ON players (fpl_element_id);

CREATE TABLE IF NOT EXISTS fixtures (
    season             TEXT    NOT NULL,
    fpl_fixture_id     INTEGER NOT NULL,
    pl_fixture_id      INTEGER,
    fpl_code           INTEGER,
    gameweek           INTEGER,
    kickoff_utc        TEXT,
    team_h             INTEGER,
    team_a             INTEGER,
    team_h_score       INTEGER,
    team_a_score       INTEGER,
    team_h_difficulty  INTEGER,
    team_a_difficulty  INTEGER,
    finished           INTEGER,
    PRIMARY KEY (season, fpl_fixture_id)
);

-- When each gameweek's transfer deadline falls, as FPL serves it ("2026-08-21T17:30:00Z").
-- The live gameweek is the first one whose deadline is still ahead; a closed season has
-- no rows here and keeps the older "last finished + 1" rule. Upserted, because FPL moves
-- deadlines (postponements, rescheduled rounds).
CREATE TABLE IF NOT EXISTS gameweeks (
    season        TEXT    NOT NULL,
    gameweek      INTEGER NOT NULL,
    deadline_utc  TEXT    NOT NULL,
    PRIMARY KEY (season, gameweek)
);

CREATE TABLE IF NOT EXISTS player_gw (
    season          TEXT    NOT NULL,
    gameweek        INTEGER NOT NULL,
    opta_code       TEXT    NOT NULL,
    fpl_fixture_id  INTEGER NOT NULL,
    was_home        INTEGER,
    opponent_team   INTEGER,
    kickoff_utc     TEXT,
    minutes         INTEGER,
    starts          INTEGER,
    goals_scored    INTEGER,
    assists         INTEGER,
    expected_goals             DOUBLE PRECISION,
    expected_assists           DOUBLE PRECISION,
    expected_goal_involvements DOUBLE PRECISION,
    expected_goals_conceded    DOUBLE PRECISION,
    clean_sheets    INTEGER,
    goals_conceded  INTEGER,
    saves           INTEGER,
    penalties_saved   INTEGER,
    penalties_missed  INTEGER,
    own_goals       INTEGER,
    yellow_cards    INTEGER,
    red_cards       INTEGER,
    tackles         INTEGER,
    recoveries      INTEGER,
    clearances_blocks_interceptions INTEGER,
    -- A count of actions, not points, and what it counts depends on position: DEF =
    -- clearances + blocks + interceptions + tackles, 2 points at 10; MID and FWD = the
    -- same + recoveries, 2 points at 12; GKP can't earn them. Began in 2025-26, so it is
    -- NULL (not measured) in 2024-25. Thresholds in code: model_rows.DC_THRESHOLD.
    defensive_contribution INTEGER,
    influence       DOUBLE PRECISION,
    creativity      DOUBLE PRECISION,
    threat          DOUBLE PRECISION,
    ict_index       DOUBLE PRECISION,
    bps             INTEGER,
    bonus           INTEGER,
    total_points    INTEGER,
    value           INTEGER,   -- price in tenths of a million AT that gameweek
    selected        INTEGER,
    transfers_balance INTEGER,
    -- FPL's own expected points for this gameweek. Only the historical mirror
    -- carries it (the live element-summary does not), so it is NULL for the
    -- current season. Kept as the baseline any model has to beat.
    xp              DOUBLE PRECISION,
    PRIMARY KEY (season, gameweek, opta_code, fpl_fixture_id)
);
CREATE INDEX IF NOT EXISTS idx_player_gw_player ON player_gw (opta_code, season, gameweek);

CREATE TABLE IF NOT EXISTS player_season (
    season          TEXT NOT NULL,
    opta_code       TEXT NOT NULL,
    minutes         INTEGER,
    starts          INTEGER,
    total_points    INTEGER,
    goals_scored    INTEGER,
    assists         INTEGER,
    expected_goals             DOUBLE PRECISION,
    expected_assists           DOUBLE PRECISION,
    expected_goal_involvements DOUBLE PRECISION,
    expected_goals_conceded    DOUBLE PRECISION,
    clean_sheets    INTEGER,
    goals_conceded  INTEGER,
    saves           INTEGER,
    yellow_cards    INTEGER,
    red_cards       INTEGER,
    own_goals       INTEGER,
    penalties_saved  INTEGER,
    penalties_missed INTEGER,
    tackles         INTEGER,
    recoveries      INTEGER,
    clearances_blocks_interceptions INTEGER,
    defensive_contribution INTEGER,
    influence       DOUBLE PRECISION,
    creativity      DOUBLE PRECISION,
    threat          DOUBLE PRECISION,
    ict_index       DOUBLE PRECISION,
    bps             INTEGER,
    bonus           INTEGER,
    start_cost      INTEGER,
    end_cost        INTEGER,
    PRIMARY KEY (season, opta_code)
);

-- Who a player was *in a given season*: position and club as they were then.
-- `players` holds only the current state (it is upserted), so it can't answer
-- "what position was he in 2024-25?" -- and players do get reclassified (MID to
-- FWD) and transferred between seasons. fpl_element_id is stored per season
-- because FPL reassigns it each summer; it is a lookup, never a join key.
CREATE TABLE IF NOT EXISTS season_players (
    season          TEXT    NOT NULL,
    opta_code       TEXT    NOT NULL,
    fpl_element_id  INTEGER,
    position        TEXT,
    fpl_team_id     INTEGER,
    PRIMARY KEY (season, opta_code)
);

-- One FPL manager's team ("entry"), per gameweek. Settled once the gameweek's
-- deadline has passed (points and rank firm up when it finishes), so upserted.
-- Contract with the UI: CLAUDE.md, "Contract: entry". No names stored, only the id.
CREATE TABLE IF NOT EXISTS entry_gw (
    season               TEXT    NOT NULL,
    entry_id             INTEGER NOT NULL,
    gameweek             INTEGER NOT NULL,
    points               INTEGER,   -- gameweek points after transfer hits
    total_points         INTEGER,
    overall_rank         INTEGER,
    bank                 INTEGER,   -- tenths of a million, as FPL serves it
    value                INTEGER,   -- squad value, tenths of a million
    event_transfers      INTEGER,
    event_transfers_cost INTEGER,
    points_on_bench      INTEGER,
    active_chip          TEXT,      -- NULL, 'wildcard', 'bboost', '3xc', 'freehit', ...
    PRIMARY KEY (season, entry_id, gameweek)
);

CREATE TABLE IF NOT EXISTS entry_picks (
    season          TEXT    NOT NULL,
    entry_id        INTEGER NOT NULL,
    gameweek        INTEGER NOT NULL,
    slot            INTEGER NOT NULL,  -- FPL's `position`: 1-11 starting XI, 12-15 bench in order
    fpl_element_id  INTEGER NOT NULL,  -- as FPL served it; kept so an unmapped pick isn't lost
    opta_code       TEXT,              -- NULL only if the element had no season_players row
    multiplier      INTEGER NOT NULL,  -- 0 benched, 1, 2 captain, 3 triple captain
    is_captain      INTEGER NOT NULL,
    is_vice_captain INTEGER NOT NULL,
    PRIMARY KEY (season, entry_id, gameweek, slot)
);

-- FPL's automatic substitutions: a starter who didn't play, replaced by the
-- first eligible bench player. FPL decides them only when the gameweek has
-- finished, so the same picks response has an empty list mid-gameweek and the
-- subs later; the latest gameweeks are re-fetched to catch them (ingest_entry).
-- Its own table, not columns on entry_picks, because it's one row per *pair*
-- (who off, who on), exactly as FPL serves it.
CREATE TABLE IF NOT EXISTS entry_auto_subs (
    season       TEXT    NOT NULL,
    entry_id     INTEGER NOT NULL,
    gameweek     INTEGER NOT NULL,
    element_out  INTEGER NOT NULL,  -- the starter who didn't play
    element_in   INTEGER NOT NULL,  -- the bench player who came in
    opta_out     TEXT,              -- NULL if unmapped, as in entry_picks
    opta_in      TEXT,
    PRIMARY KEY (season, entry_id, gameweek, element_out)
);

-- Every transfer the team made this season (task 012a), costs in tenths of a
-- million. Stored as facts only: purchase/selling-price logic belongs to readers.
-- Contract: docs/contracts.md, "Contract: entry". Natural key is (time,
-- element_in): one timestamped move per player bought.
CREATE TABLE IF NOT EXISTS entry_transfers (
    season           TEXT    NOT NULL,
    entry_id         INTEGER NOT NULL,
    event            INTEGER NOT NULL,   -- gameweek the transfer counts for
    time             TEXT    NOT NULL,   -- ISO-8601 UTC, as FPL serves it
    element_in       INTEGER NOT NULL,
    element_in_cost  INTEGER,            -- price paid
    element_out      INTEGER,
    element_out_cost INTEGER,            -- price received
    opta_in          TEXT,               -- NULL if unmapped, as in entry_picks
    opta_out         TEXT,
    PRIMARY KEY (season, entry_id, time, element_in)
);

-- European and cup matches of that season's Premier League clubs (task 014), from the
-- Premier League's own API. Facts about the schedule only: no goals, xG or cards.
-- Names are kept because opponents such as PSG are not in `teams`.
CREATE TABLE IF NOT EXISTS cup_fixtures (
    pl_fixture_id    INTEGER PRIMARY KEY,
    season           TEXT    NOT NULL,
    competition      TEXT    NOT NULL,   -- UCL, UEL, UECL, FAC, EFL
    kickoff_utc      TEXT,               -- same format as fixtures.kickoff_utc
    home_pl_team_id  INTEGER,            -- = teams.pl_team_id for our clubs
    away_pl_team_id  INTEGER,
    home_name        TEXT,
    away_name        TEXT,
    status           TEXT,               -- C finished, U upcoming, L live
    extra_time       INTEGER
);
CREATE INDEX IF NOT EXISTS idx_cup_fixtures_season ON cup_fixtures (season, competition);

-- Who was in the matchday squad of a Premier League club, and for how long he played.
-- An unused substitute is 0/0/0; a player not in the squad has no row (FPL's data can't
-- tell "not selected" from "injured" either). Opponents' players are not stored.
-- opta_code is not a foreign key on purpose: players who left the league are kept too.
CREATE TABLE IF NOT EXISTS cup_player_match (
    pl_fixture_id   INTEGER NOT NULL,
    opta_code       TEXT    NOT NULL,
    pl_team_id      INTEGER NOT NULL,
    started         INTEGER NOT NULL,
    came_on         INTEGER NOT NULL,
    minutes         INTEGER NOT NULL,
    PRIMARY KEY (pl_fixture_id, opta_code)
);

-- FPL's order of set-piece takers at every bootstrap fetch (task 007). Contract:
-- docs/contracts.md, "Contract: set_piece_orders". Its own table because player_snapshots is
-- append-only and cannot be backfilled; derived from the raw archive, so it is upserted.
CREATE TABLE IF NOT EXISTS set_piece_orders (
    fetched_at       TEXT    NOT NULL,   -- raw_fetches.fetched_at of the bootstrap
    season           TEXT    NOT NULL,
    gameweek         INTEGER,
    opta_code        TEXT    NOT NULL,
    penalties_order  INTEGER,
    corners_order    INTEGER,
    direct_fk_order  INTEGER,
    PRIMARY KEY (fetched_at, opta_code)
);

-- APPEND ONLY. Never UPDATE a row in this table; see module docstring.
CREATE TABLE IF NOT EXISTS player_snapshots (
    snapshot_ts     TEXT    NOT NULL,
    season          TEXT,
    gameweek        INTEGER,
    opta_code       TEXT    NOT NULL,
    now_cost        INTEGER,
    cost_change_event  INTEGER,
    cost_change_start  INTEGER,
    selected_by_percent DOUBLE PRECISION,
    status          TEXT,
    news            TEXT,
    news_added      TEXT,
    chance_of_playing_this_round INTEGER,
    chance_of_playing_next_round INTEGER,
    form            DOUBLE PRECISION,
    points_per_game DOUBLE PRECISION,
    total_points    INTEGER,
    minutes         INTEGER,
    ep_this         DOUBLE PRECISION,
    ep_next         DOUBLE PRECISION,
    transfers_in_event  INTEGER,
    transfers_out_event INTEGER,
    value_season    DOUBLE PRECISION,
    PRIMARY KEY (snapshot_ts, opta_code)
);
CREATE INDEX IF NOT EXISTS idx_snapshots_player ON player_snapshots (opta_code, snapshot_ts);

CREATE TABLE IF NOT EXISTS raw_fetches (
    id           BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
    url          TEXT NOT NULL,
    source       TEXT NOT NULL,
    fetched_at   TEXT NOT NULL,
    http_status  INTEGER,
    sha256       TEXT,
    path         TEXT
);
CREATE INDEX IF NOT EXISTS idx_raw_source ON raw_fetches (source, fetched_at);

-- Guard the append-only rule at the database level rather than trusting every
-- future caller to remember it. Row triggers don't see TRUNCATE, so it gets its own
-- statement-level trigger.
CREATE OR REPLACE FUNCTION player_snapshots_guard() RETURNS trigger AS $$
BEGIN
    IF TG_OP = 'UPDATE' THEN
        RAISE EXCEPTION 'player_snapshots is append-only: updating a snapshot destroys the point-in-time record the models depend on';
    ELSIF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'player_snapshots is append-only: rows must not be deleted';
    ELSE
        RAISE EXCEPTION 'player_snapshots is append-only: the table must not be truncated';
    END IF;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE TRIGGER player_snapshots_no_update
BEFORE UPDATE ON player_snapshots
FOR EACH ROW EXECUTE FUNCTION player_snapshots_guard();

CREATE OR REPLACE TRIGGER player_snapshots_no_delete
BEFORE DELETE ON player_snapshots
FOR EACH ROW EXECUTE FUNCTION player_snapshots_guard();

CREATE OR REPLACE TRIGGER player_snapshots_no_truncate
BEFORE TRUNCATE ON player_snapshots
FOR EACH STATEMENT EXECUTE FUNCTION player_snapshots_guard();
"""

# Tables whose contents are derived and can be rebuilt from data/raw/.
FACT_TABLES = ("teams", "players", "season_players", "fixtures", "gameweeks", "player_gw", "player_season",
               "entry_gw", "entry_picks", "entry_auto_subs", "entry_transfers",
               "cup_fixtures", "cup_player_match", "set_piece_orders")
ALL_TABLES = FACT_TABLES + ("player_snapshots", "raw_fetches")


class Row(tuple):
    """A result row you can index by position or by column name: r[0], r["name"], keys(), dict(r), tuple(r).

    Kept so the hundreds of call sites written for the old driver's row type stay as they are.
    Iterating yields values (not keys), which is what makes tuple(r) and `a, b = r` work.
    """

    _keys: tuple[str, ...]

    def __new__(cls, values: Iterable[Any], keys: tuple[str, ...]) -> "Row":
        self = super().__new__(cls, values)
        self._keys = keys
        return self

    def __getitem__(self, item):
        if isinstance(item, str):
            try:
                return super().__getitem__(self._keys.index(item))
            except ValueError:
                raise IndexError(f"No item with that key: {item!r}") from None
        return super().__getitem__(item)

    def keys(self) -> list[str]:
        return list(self._keys)


def _row_factory(cursor):
    keys = tuple(c.name for c in cursor.description) if cursor.description else ()
    return lambda values: Row(values, keys)


def connect(dsn: str | None = None, readonly: bool = False) -> psycopg.Connection:
    """Open a connection. The password comes from ~/.pgpass (libpq reads it), never from code.

    readonly=True is the UI's session: autocommit (so no transaction is ever left open
    holding locks), writes refused by the server, and a short lock_timeout so a page waits
    at most 5 s behind a rebuild's DROP TABLE instead of hanging.
    """
    conn = psycopg.connect(dsn or DSN, row_factory=_row_factory, autocommit=readonly)
    # Without this, AVG / SUM(bigint) / "/ 10.0" come back as Decimal, which breaks pandas
    # and the templates. Float is what the old engine gave us.
    conn.adapters.register_loader("numeric", FloatLoader)
    if readonly:
        conn.execute("SET default_transaction_read_only = on")
        conn.execute("SET lock_timeout = '5s'")
    return conn


def read_df(conn: psycopg.Connection, sql: str, params: Any = None) -> pd.DataFrame:
    """Run a query into a DataFrame. Replaces pd.read_sql*, which doesn't take raw psycopg connections."""
    with conn.cursor(row_factory=psycopg.rows.tuple_row) as cur:
        cur.execute(sql, params)
        cols = [c.name for c in cur.description]
        return pd.DataFrame.from_records(cur.fetchall(), columns=cols, coerce_float=True)


# Columns added after a table was first created. CREATE TABLE IF NOT EXISTS
# never alters an existing table, so a database made before the column existed
# would silently lack it. Each entry is applied once, only where missing.
# Append-only list: never edit or reorder past entries.
MIGRATIONS: tuple[tuple[str, str, str], ...] = (
    ("player_gw", "xp", "DOUBLE PRECISION"),
)


def _migrate(conn: psycopg.Connection) -> None:
    for table, column, decl in MIGRATIONS:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {decl}")


def init_db(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)
    _migrate(conn)
    conn.commit()


def has_table(conn: psycopg.Connection, table: str) -> bool:
    """Catalog check. Never probe by running a query and catching the error: in Postgres
    a failed statement poisons the whole transaction until a rollback."""
    return conn.execute("SELECT to_regclass(%s) IS NOT NULL", (table,)).fetchone()[0]


def has_column(conn: psycopg.Connection, table: str, column: str) -> bool:
    return conn.execute(
        "SELECT EXISTS (SELECT 1 FROM information_schema.columns "
        "WHERE table_schema = current_schema() AND table_name = %s AND column_name = %s)",
        (table, column),
    ).fetchone()[0]


def _executemany(conn: psycopg.Connection, sql: str, rows: Sequence[dict[str, Any]], cols: list[str]) -> int:
    with conn.cursor() as cur:
        cur.executemany(sql, [tuple(r[c] for c in cols) for r in rows])
        # rowcount after executemany is the total across the batch (ON CONFLICT DO NOTHING
        # skips don't count).
        return cur.rowcount


def upsert(
    conn: psycopg.Connection,
    table: str,
    rows: Sequence[dict[str, Any]],
    key: Sequence[str],
) -> int:
    """INSERT ... ON CONFLICT DO UPDATE over `key`, so re-runs are idempotent.

    Upstream revises finished matches for a day or two (bonus points, xG), so
    re-fetching must correct existing rows rather than fail or duplicate.
    """
    if not rows:
        return 0
    cols = list(rows[0].keys())
    placeholders = ", ".join("%s" for _ in cols)
    updates = [c for c in cols if c not in key]
    set_clause = ", ".join(f"{c}=excluded.{c}" for c in updates)
    sql = (
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders}) "
        f"ON CONFLICT ({', '.join(key)}) DO "
        + (f"UPDATE SET {set_clause}" if updates else "NOTHING")
    )
    _executemany(conn, sql, rows, cols)
    conn.commit()
    return len(rows)


def append(conn: psycopg.Connection, table: str, rows: Sequence[dict[str, Any]]) -> int:
    """Insert-only write for point-in-time tables.

    Uses DO NOTHING rather than DO UPDATE: re-running a snapshot within the same
    timestamp is a harmless no-op, but it must never overwrite what was recorded.
    """
    if not rows:
        return 0
    cols = list(rows[0].keys())
    placeholders = ", ".join("%s" for _ in cols)
    sql = (
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders}) "
        f"ON CONFLICT DO NOTHING"
    )
    _executemany(conn, sql, rows, cols)
    conn.commit()
    return len(rows)


def insert_missing(
    conn: psycopg.Connection,
    table: str,
    rows: Sequence[dict[str, Any]],
) -> int:
    """Insert rows whose key is absent; leave existing rows untouched.

    For adding *old* records to a current-state table: the historical backfill
    must add players who have since left the league to `players`, but must not
    overwrite current players with their stale past-season details. Returns the
    number of rows actually inserted.
    """
    if not rows:
        return 0
    cols = list(rows[0].keys())
    placeholders = ", ".join("%s" for _ in cols)
    n = _executemany(
        conn,
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders}) ON CONFLICT DO NOTHING",
        rows,
        cols,
    )
    conn.commit()
    return n


def table_counts(conn: psycopg.Connection, tables: Iterable[str] = ALL_TABLES) -> dict[str, int]:
    out: dict[str, int] = {}
    for t in tables:
        out[t] = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] if has_table(conn, t) else -1
    return out
