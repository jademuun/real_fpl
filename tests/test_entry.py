"""Entry (one manager's team): transforms and the incremental fetch.

Samples follow the real response shapes (checked 27 Nov 2026) with made-up
values and entry id 1. The fetch is tested with a stand-in fetcher, never the
network.
"""

from __future__ import annotations

import pytest

from real_fpl import db
from real_fpl.sources import fpl as fpl_source
from real_fpl.transform import entry

S = "2026-27"

HISTORY = {
    "current": [
        {"event": 1, "points": 65, "total_points": 65, "overall_rank": 1000, "bank": 0,
         "value": 1000, "event_transfers": 0, "event_transfers_cost": 0, "points_on_bench": 0},
        {"event": 2, "points": 40, "total_points": 105, "overall_rank": 900, "bank": 7,
         "value": 1003, "event_transfers": 2, "event_transfers_cost": 4, "points_on_bench": 9},
    ],
    "past": [],
    "chips": [{"name": "bboost", "time": "2026-08-17T22:27:19Z", "event": 1}],
}


def picks(gw):
    return {
        "active_chip": None, "automatic_subs": [], "entry_history": {"event": gw},
        "picks": [
            {"element": 10, "position": 1, "multiplier": 1, "is_captain": False,
             "is_vice_captain": False, "element_type": 1},
            {"element": 20, "position": 2, "multiplier": 2, "is_captain": True,
             "is_vice_captain": False, "element_type": 3},
            {"element": 99, "position": 12, "multiplier": 0, "is_captain": False,
             "is_vice_captain": True, "element_type": 1},
        ],
    }


TRANSFERS = [
    {"element_in": 20, "element_in_cost": 55, "element_out": 10, "element_out_cost": 50,
     "entry": 1, "event": 2, "time": "2026-08-20T10:00:00.5Z"},
    {"element_in": 10, "element_in_cost": 50, "element_out": 20, "element_out_cost": 56,
     "entry": 1, "event": 3, "time": "2026-08-27T10:00:00Z"},
    {"element_in": 99, "element_in_cost": 40, "element_out": 10, "element_out_cost": 51,
     "entry": 1, "event": 3, "time": "2026-08-27T10:00:01Z"},
]


def test_transfers_rows_map_opta_and_keep_unmapped_as_null():
    rows = entry.entry_transfers_rows(TRANSFERS, S, 1, {10: "p10", 20: "p20"})
    assert len(rows) == 3
    assert rows[0] == {"season": S, "entry_id": 1, "event": 2, "time": "2026-08-20T10:00:00.5Z",
                       "element_in": 20, "element_in_cost": 55, "element_out": 10,
                       "element_out_cost": 50, "opta_in": "p20", "opta_out": "p10"}
    assert rows[2]["opta_in"] is None and rows[2]["opta_out"] == "p10"
    assert entry.entry_transfers_rows([], S, 1, {}) == []


def test_ingest_stores_transfers_and_a_second_run_does_not_duplicate(conn, monkeypatch):
    monkeypatch.setattr(fpl_source, "fpl_fetcher", lambda conn: StubFetcher(HISTORY))
    assert fpl_source.ingest_entry(conn, 1)["transfers"] == 3
    fpl_source.ingest_entry(conn, 1)
    assert conn.execute("SELECT COUNT(*) FROM entry_transfers").fetchone()[0] == 3
    assert conn.execute("SELECT opta_in FROM entry_transfers WHERE element_in=99").fetchone()[0] is None


def test_entry_gw_rows_carry_the_chip_of_each_gameweek():
    rows = entry.entry_gw_rows(HISTORY, S, 1)
    assert [(r["gameweek"], r["active_chip"]) for r in rows] == [(1, "bboost"), (2, None)]
    assert rows[1]["event_transfers_cost"] == 4 and rows[1]["bank"] == 7


def test_unmapped_pick_is_kept_with_its_element_id():
    rows = entry.entry_picks_rows(picks(1), S, 1, 1, {10: "p10", 20: "p20"})
    by_slot = {r["slot"]: r for r in rows}
    assert by_slot[2]["opta_code"] == "p20" and by_slot[2]["is_captain"] == 1
    assert by_slot[2]["multiplier"] == 2
    assert by_slot[12]["opta_code"] is None and by_slot[12]["fpl_element_id"] == 99
    assert by_slot[12]["multiplier"] == 0 and by_slot[12]["is_vice_captain"] == 1


class StubFetcher:
    """Answers by URL and records what was asked for."""

    def __init__(self, history):
        self.history, self.urls = history, []

    def get_json(self, url, params=None, *, label, archive=True):
        self.urls.append(url)
        if url.endswith("/transfers/"):
            return TRANSFERS
        if url.endswith("/history/"):
            return self.history
        return picks(int(url.rstrip("/").split("/")[-2]))


@pytest.fixture
def conn(dsn):
    c = db.connect(dsn)
    db.init_db(c)
    db.upsert(c, "season_players",
              [{"season": S, "opta_code": "p10", "fpl_element_id": 10},
               {"season": S, "opta_code": "p20", "fpl_element_id": 20}],
              key=("season", "opta_code"))
    return c


def test_fetch_only_new_gameweeks_plus_the_latest_two(conn, monkeypatch):
    stub = StubFetcher(HISTORY)
    monkeypatch.setattr(fpl_source, "fpl_fetcher", lambda conn: stub)

    first = fpl_source.ingest_entry(conn, 1)
    assert first["picks_fetched_for"] == [1, 2]

    history = {**HISTORY, "current": HISTORY["current"] + [{**HISTORY["current"][1], "event": 3}]}
    stub.history = history
    second = fpl_source.ingest_entry(conn, 1)
    # GW1 is settled and stored: not fetched again. GW3 is new, and GW2 is
    # re-fetched because its auto subs may only have appeared since.
    assert second["picks_fetched_for"] == [2, 3]

    third = fpl_source.ingest_entry(conn, 1)
    assert third["picks_fetched_for"] == [2, 3]  # only the latest two
    assert conn.execute("SELECT COUNT(*) FROM entry_picks").fetchone()[0] == 9
    assert conn.execute("SELECT COUNT(*) FROM entry_gw").fetchone()[0] == 3


def test_entry_id_comes_only_from_the_environment(monkeypatch):
    from real_fpl.config import entry_id

    monkeypatch.delenv("REAL_FPL_ENTRY_ID", raising=False)
    assert entry_id() is None
    monkeypatch.setenv("REAL_FPL_ENTRY_ID", " 42 ")
    assert entry_id() == 42
    monkeypatch.setenv("REAL_FPL_ENTRY_ID", "abc")
    with pytest.raises(ValueError):
        entry_id()


SUBBED = {**picks(1), "automatic_subs": [
    {"entry": 1, "element_in": 99, "element_out": 10, "event": 1}]}


def test_auto_subs_rows_map_both_players():
    rows = entry.entry_auto_subs_rows(SUBBED, S, 1, 1, {10: "p10"})
    assert rows == [{"season": S, "entry_id": 1, "gameweek": 1, "element_out": 10,
                     "element_in": 99, "opta_out": "p10", "opta_in": None}]
    # Mid-gameweek FPL serves an empty list (or, defensively, nothing at all).
    assert entry.entry_auto_subs_rows(picks(1), S, 1, 1, {}) == []
    assert entry.entry_auto_subs_rows({"picks": []}, S, 1, 1, {}) == []


def test_fetch_stores_auto_subs_once_they_appear(conn, monkeypatch):
    stub = StubFetcher(HISTORY)
    monkeypatch.setattr(fpl_source, "fpl_fetcher", lambda conn: stub)
    assert fpl_source.ingest_entry(conn, 1)["auto_subs"] == 0
    # GW2 finishes; FPL now lists a sub in its picks response.
    stub_picks = picks
    monkeypatch.setattr(stub, "get_json", lambda url, params=None, *, label, archive=True: (
        TRANSFERS if url.endswith("/transfers/") else
        HISTORY if url.endswith("/history/") else
        {**stub_picks(2), "automatic_subs": [{"element_in": 99, "element_out": 10, "event": 2}]}))
    assert fpl_source.ingest_entry(conn, 1)["auto_subs"] == 2  # GW1 and GW2 re-fetched
    assert [tuple(r) for r in conn.execute(
        "SELECT gameweek, element_out, element_in, opta_out FROM entry_auto_subs"
        " ORDER BY gameweek")] == [(1, 10, 99, "p10"), (2, 10, 99, "p10")]


def test_reparse_uses_the_newest_archived_response(conn, tmp_path, monkeypatch):
    import gzip
    import json

    monkeypatch.setattr(fpl_source, "PROJECT_ROOT", tmp_path)

    def archive(name, body, fetched_at, gw=1):
        with gzip.open(tmp_path / name, "wt") as fh:
            json.dump(body, fh)
        conn.execute("INSERT INTO raw_fetches (url, source, fetched_at, http_status, path)"
                     " VALUES (%s, 'fpl', %s, 200, %s)",
                     (f"https://x/api/entry/1/event/{gw}/picks/", fetched_at, name))

    # At the deadline: no subs yet. After the gameweek: one sub. Newest wins.
    archive("a.json.gz", picks(1), "2026-08-15T10:00:00+00:00")
    archive("b.json.gz", SUBBED, "2026-08-19T10:00:00+00:00")
    conn.execute("INSERT INTO raw_fetches (url, source, fetched_at, http_status, path)"
                 " VALUES ('https://x/api/entry/1/event/2/picks/', 'fpl', 'z', 200, 'gone.json.gz')")
    # Two transfers responses: the older has one transfer, the newest all three.
    with gzip.open(tmp_path / "t1.json.gz", "wt") as fh:
        json.dump(TRANSFERS[:1], fh)
    conn.execute("INSERT INTO raw_fetches (url, source, fetched_at, http_status, path)"
                 " VALUES ('https://x/api/entry/1/transfers/', 'fpl', %s, 200, 't1.json.gz')",
                 ("2026-08-20T11:00:00+00:00",))
    with gzip.open(tmp_path / "t2.json.gz", "wt") as fh:
        json.dump(TRANSFERS, fh)
    conn.execute("INSERT INTO raw_fetches (url, source, fetched_at, http_status, path)"
                 " VALUES ('https://x/api/entry/1/transfers/', 'fpl', %s, 200, 't2.json.gz')",
                 ("2026-08-28T11:00:00+00:00",))
    r = fpl_source.reparse_entry(conn, 1)
    assert r == {"gameweeks": [1, 2], "auto_subs": 1, "transfers": 3, "missing_files": 1}
    assert conn.execute("SELECT COUNT(*) FROM entry_transfers").fetchone()[0] == 3
    assert conn.execute("SELECT COUNT(*) FROM entry_picks").fetchone()[0] == 3
    assert [tuple(r) for r in conn.execute("SELECT element_in FROM entry_auto_subs")] == [(99,)]


def test_a_database_error_in_the_entry_fetch_does_not_stop_the_steps_after_it(dsn, monkeypatch):
    """After a database error the transaction is dead until a rollback, so the CLI must roll
    back where it swallows the error, or --all's fixtures and histories fail too."""
    from typer.testing import CliRunner

    from real_fpl import cli

    c = db.connect(dsn)
    db.init_db(c)
    monkeypatch.setattr(cli.db, "connect", lambda *a, **k: c)
    monkeypatch.setenv("REAL_FPL_ENTRY_ID", "1")
    ran = []

    def bad_entry(conn, eid):
        conn.execute("SELECT * FROM no_such_table")   # poisons the transaction

    def later(name):
        def step(conn, *a, **k):
            conn.execute("SELECT 1")                  # raises if the transaction is still dead
            ran.append(name)
            return {"players_fetched": 0, "player_gw_rows": 0, "player_season_rows": 0,
                    "failures": []} if name == "histories" else 1
        return step

    monkeypatch.setattr(fpl_source, "fetch_bootstrap", lambda conn: ({}, None))
    monkeypatch.setattr(fpl_source, "ingest_snapshot", lambda conn, b, f=None: {
        "gameweek": 1, "snapshot_ts": "t", "players": 0, "snapshots": 0})
    monkeypatch.setattr(fpl_source, "ingest_entry", bad_entry)
    monkeypatch.setattr(fpl_source, "ingest_fixtures", later("fixtures"))
    monkeypatch.setattr(fpl_source, "ingest_player_histories", later("histories"))
    result = CliRunner().invoke(cli.app, ["fetch-fpl", "--all"])
    assert result.exit_code == 0, result.output
    assert ran == ["fixtures", "histories"]


# ---------------------------------------------------------------------------
# fetch-fpl: deadlines with the snapshot, fixtures in every run
# ---------------------------------------------------------------------------

def _cli_run(dsn, monkeypatch, args, fixtures_step, bootstrap):
    """Run `fetch-fpl` with the real snapshot ingest on a sample bootstrap, a stand-in for
    the fixtures fetch, and the histories recorded rather than fetched. No network."""
    from typer.testing import CliRunner

    from real_fpl import cli

    c = db.connect(dsn)
    db.init_db(c)
    monkeypatch.setattr(cli.db, "connect", lambda *a, **k: c)
    monkeypatch.delenv("REAL_FPL_ENTRY_ID", raising=False)
    ran = []

    def fixtures(conn):
        ran.append("fixtures")
        return fixtures_step(conn)

    def histories(conn, b, progress=None):
        ran.append("histories")
        return {"players_fetched": 0, "player_gw_rows": 0, "player_season_rows": 0,
                "failures": []}

    monkeypatch.setattr(fpl_source, "fetch_bootstrap", lambda conn: (bootstrap, None))
    monkeypatch.setattr(fpl_source, "ingest_fixtures", fixtures)
    monkeypatch.setattr(fpl_source, "ingest_player_histories", histories)
    result = CliRunner().invoke(cli.app, ["fetch-fpl", *args])
    return result, ran, c


def _sample_bootstrap():
    import json
    from pathlib import Path

    return json.loads((Path(__file__).parent / "fixtures" / "bootstrap_sample.json").read_text())


def test_snapshot_run_fetches_fixtures_but_not_histories(dsn, monkeypatch):
    result, ran, c = _cli_run(dsn, monkeypatch, ["--snapshot"], lambda conn: 380,
                              _sample_bootstrap())
    assert result.exit_code == 0, result.output
    assert ran == ["fixtures"]
    assert c.execute("SELECT COUNT(*) FROM player_snapshots").fetchone()[0] > 0
    assert c.execute("SELECT COUNT(*) FROM gameweeks").fetchone()[0] == len(
        _sample_bootstrap()["events"])


@pytest.mark.parametrize("flags, expected", [(["--snapshot"], ["fixtures"]),
                                             (["--all"], ["fixtures", "histories"])])
@pytest.mark.parametrize("failure", ["network", "database"])
def test_a_fixtures_failure_keeps_the_snapshot_and_the_run_going(
        dsn, monkeypatch, flags, expected, failure):
    def broken(conn):
        if failure == "database":
            conn.execute("SELECT * FROM no_such_table")   # poisons the transaction
        raise RuntimeError("fixtures endpoint is down")

    result, ran, c = _cli_run(dsn, monkeypatch, flags, broken, _sample_bootstrap())
    assert result.exit_code == 0, result.output
    assert "fixtures fetch failed" in result.output
    assert ran == expected                                # --all still ran the histories
    assert c.execute("SELECT COUNT(*) FROM player_snapshots").fetchone()[0] > 0
    c.execute("SELECT 1")                                 # the connection is usable again


def test_deadlines_are_stored_after_the_snapshot_and_cannot_undo_it(dsn, monkeypatch):
    c = db.connect(dsn)
    db.init_db(c)
    bootstrap = _sample_bootstrap()
    monkeypatch.setattr(fpl_source, "load_config", lambda: {"current_season": S})
    # Re-runs upsert (FPL moves deadlines) while the snapshot append is a no-op re-run.
    first = fpl_source.ingest_snapshot(c, bootstrap)
    assert first["deadlines"] == len(bootstrap["events"])
    n_snaps = c.execute("SELECT COUNT(*) FROM player_snapshots").fetchone()[0]
    assert n_snaps == first["snapshots"] > 0

    # A deadlines failure -- here a database error -- is swallowed after the snapshot is
    # committed, and leaves the connection usable.
    def boom(bootstrap, season):
        c.execute("SELECT * FROM no_such_table")
    monkeypatch.setattr(fpl_source.players, "gameweeks_rows", boom)
    c.execute("DELETE FROM gameweeks")
    second = fpl_source.ingest_snapshot(c, bootstrap)
    assert second["deadlines"] == 0
    assert c.execute("SELECT COUNT(*) FROM player_snapshots").fetchone()[0] >= n_snaps
