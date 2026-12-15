"""Storage invariant tests.

The point-in-time guarantee is the one thing in this project that cannot be
repaired after the fact: if a snapshot is overwritten, the old value is gone from
every source, forever. So it is enforced by database trigger and tested here.
"""

from __future__ import annotations

import psycopg
import pytest

from real_fpl import db


@pytest.fixture
def conn(dsn):
    c = db.connect(dsn)
    db.init_db(c)
    return c


def _snapshot(ts: str, opta: str = "p223094", cost: int = 150) -> dict:
    return {"snapshot_ts": ts, "season": "2026-27", "gameweek": 3,
            "opta_code": opta, "now_cost": cost}


def test_upsert_is_idempotent(conn):
    row = {"opta_code": "p1", "web_name": "Test", "fpl_element_id": 1}
    for _ in range(3):
        db.upsert(conn, "players", [row], key=("opta_code",))
    assert conn.execute("SELECT COUNT(*) FROM players").fetchone()[0] == 1


def test_upsert_corrects_existing_rows(conn):
    """Upstream revises finished matches; a re-fetch must overwrite, not fail."""
    db.upsert(conn, "players", [{"opta_code": "p1", "web_name": "Old"}], key=("opta_code",))
    db.upsert(conn, "players", [{"opta_code": "p1", "web_name": "New"}], key=("opta_code",))
    assert conn.execute("SELECT web_name FROM players").fetchone()[0] == "New"


def test_snapshots_accumulate_across_timestamps(conn):
    db.append(conn, "player_snapshots", [_snapshot("2026-09-11T10:00:00+00:00", cost=150)])
    db.append(conn, "player_snapshots", [_snapshot("2026-09-12T10:00:00+00:00", cost=151)])
    costs = [r[0] for r in conn.execute(
        "SELECT now_cost FROM player_snapshots ORDER BY snapshot_ts")]
    assert costs == [150, 151], "price history must be preserved, not overwritten"


def test_snapshot_reinsert_at_same_ts_is_a_noop(conn):
    db.append(conn, "player_snapshots", [_snapshot("2026-09-11T10:00:00+00:00", cost=150)])
    db.append(conn, "player_snapshots", [_snapshot("2026-09-11T10:00:00+00:00", cost=999)])
    assert conn.execute("SELECT COUNT(*) FROM player_snapshots").fetchone()[0] == 1
    assert conn.execute("SELECT now_cost FROM player_snapshots").fetchone()[0] == 150


def test_snapshots_reject_update(conn):
    db.append(conn, "player_snapshots", [_snapshot("2026-09-11T10:00:00+00:00")])
    with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
        conn.execute("UPDATE player_snapshots SET now_cost = 1")


def test_snapshots_reject_delete(conn):
    db.append(conn, "player_snapshots", [_snapshot("2026-09-11T10:00:00+00:00")])
    with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
        conn.execute("DELETE FROM player_snapshots")


def test_snapshots_reject_truncate(conn):
    """Row triggers don't see TRUNCATE, so it has its own statement-level trigger."""
    db.append(conn, "player_snapshots", [_snapshot("2026-09-11T10:00:00+00:00")])
    with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
        conn.execute("TRUNCATE player_snapshots")


def test_readonly_connection_cannot_write(dsn, conn):
    conn.commit()
    ro = db.connect(dsn, readonly=True)
    assert ro.execute("SELECT COUNT(*) FROM players").fetchone()[0] == 0
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        ro.execute("INSERT INTO players (opta_code) VALUES ('p1')")


def test_row_supports_index_name_dict_and_tuple(conn):
    r = conn.execute("SELECT 1 AS a, 'x' AS b").fetchone()
    assert r[0] == 1 and r["a"] == 1 and r[1] == "x" and r["b"] == "x"
    assert r.keys() == ["a", "b"]
    assert dict(r) == {"a": 1, "b": "x"}
    assert tuple(r) == (1, "x")
    a, b = r
    assert (a, b) == (1, "x")
    with pytest.raises(IndexError):
        r["nope"]


def test_numeric_comes_back_as_float(conn):
    """AVG / SUM(bigint) / "/ 10.0" are numeric in Postgres: Decimal would break pandas."""
    v = conn.execute("SELECT AVG(x) FROM (VALUES (1), (2)) t(x)").fetchone()[0]
    assert isinstance(v, float) and v == 1.5


def test_insert_missing_counts_only_rows_inserted(conn):
    db.upsert(conn, "players", [{"opta_code": "p1", "web_name": "A"}], key=("opta_code",))
    rows = [{"opta_code": "p1", "web_name": "B"}, {"opta_code": "p2", "web_name": "C"}]
    assert db.insert_missing(conn, "players", rows) == 1
    assert conn.execute("SELECT web_name FROM players WHERE opta_code='p1'").fetchone()[0] == "A"


def test_table_counts_marks_missing_tables_without_poisoning_the_transaction(dsn):
    c = db.connect(dsn)
    counts = db.table_counts(c, ["players"])
    assert counts == {"players": -1}
    db.init_db(c)
    assert db.table_counts(c, ["players"]) == {"players": 0}


def test_empty_writes_are_safe(conn):
    assert db.upsert(conn, "players", [], key=("opta_code",)) == 0
    assert db.append(conn, "player_snapshots", []) == 0


def test_migration_adds_xp_to_an_old_database(dsn):
    """A database created before `xp` existed must gain the column on init_db."""
    conn = db.connect(dsn)
    conn.execute("CREATE TABLE player_gw (season TEXT, gameweek INTEGER, opta_code TEXT, "
                 "fpl_fixture_id INTEGER, PRIMARY KEY (season, gameweek, opta_code, fpl_fixture_id))")
    db.init_db(conn)
    assert db.has_column(conn, "player_gw", "xp")
    db.init_db(conn)  # and running it again is harmless
