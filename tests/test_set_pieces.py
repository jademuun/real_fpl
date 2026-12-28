"""set_piece_orders: the change logic (pure), the live path, the reparse, and the pages."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from real_fpl import db
from real_fpl.sources import fpl as fpl_source
from real_fpl.transform import set_pieces as sp
from real_fpl.web import queries
from real_fpl.web.app import create_app

S = "2026-27"
FIXTURE = Path(__file__).parent / "fixtures" / "bootstrap_set_pieces.json"


def row(n, gw, code, p=None, c=None, f=None):
    """One set_piece_orders row; n orders the fetches in time."""
    return {"fetched_at": f"2026-10-{n:02d}T08:00:00+00:00", "gameweek": gw, "opta_code": code,
            "penalties_order": p, "corners_order": c, "direct_fk_order": f}


def fetches(*per_gw):
    """per_gw: (gameweek, {code: (p, c, f)}) in time order -> rows."""
    out = []
    for n, (gw, players) in enumerate(per_gw, start=1):
        out += [row(n, gw, code, *orders) for code, orders in players.items()]
    return out


NONE = (None, None, None)


def test_gained_p1_is_new_since_its_first_gameweek():
    r = sp.analyse(fetches((10, {"a": NONE}), (13, {"a": NONE}), (14, {"a": (1, None, None)}),
                           (15, {"a": (1, None, None)})))
    a = r["players"]["a"]
    assert a["current"] == ["P1"] and a["new"] == {"P1": 14} and a["lost"] == {}
    assert sp.plain(a) == "P1*"
    assert sp.history_lines(a) == ["GW14: P1"]


def test_lost_p1():
    r = sp.analyse(fetches((10, {"a": (1, None, None)}), (12, {"a": (1, None, None)}),
                           (13, {"a": NONE})))
    a = r["players"]["a"]
    assert a["current"] == [] and a["lost"] == {"P1": 13} and a["new"] == {}
    assert sp.plain(a) == "-P1*"
    assert sp.history_lines(a) == ["GW10: P1", "GW13: no role"]


def test_p1_to_p2_is_a_lost_p1_and_a_new_p2():
    r = sp.analyse(fetches((10, {"a": (1, 2, None)}), (13, {"a": (2, 2, None)})))
    a = r["players"]["a"]
    assert a["current"] == ["P2", "C2"] and a["new"] == {"P2": 13} and a["lost"] == {"P1": 13}


def test_no_reference_fetch_shows_no_change():
    # newest is GW12; nothing is 3 gameweeks older
    r = sp.analyse(fetches((10, {"a": NONE}), (12, {"a": (1, None, None)})))
    a = r["players"]["a"]
    assert r["reference_gameweek"] is None
    assert a["current"] == ["P1"] and a["new"] == {} and a["lost"] == {}


def test_a_reference_older_than_g_minus_5_shows_no_change():
    r = sp.analyse(fetches((3, {"a": NONE}), (11, {"a": (1, None, None)})))   # 11 - 5 = 6 > 3
    assert r["reference_gameweek"] is None and r["players"]["a"]["new"] == {}
    assert r["gaps"] == [(4, 10)] and sp.gap_note(r["gaps"]) == "no saved data for GW4-10"
    # exactly g - 5 is still fine
    r = sp.analyse(fetches((6, {"a": NONE}), (11, {"a": (1, None, None)})))
    assert r["reference_gameweek"] == 6 and r["players"]["a"]["new"] == {"P1": 11}


def test_a_player_new_to_the_season_had_no_role_at_the_reference():
    r = sp.analyse(fetches((10, {"a": NONE}), (13, {"a": NONE, "b": (1, None, None)})))
    assert r["players"]["b"]["new"] == {"P1": 13}


def test_gained_lost_and_gained_again_counts_from_the_last_gain():
    # g = 15, reference = the GW12 fetch (no role): the run of "has P1" began at GW15
    r = sp.analyse(fetches((11, {"a": NONE}), (12, {"a": NONE}), (13, {"a": (1, None, None)}),
                           (14, {"a": NONE}), (15, {"a": (1, None, None)})))
    a = r["players"]["a"]
    assert a["new"] == {"P1": 15}
    assert sp.history_lines(a) == ["GW13: P1", "GW14: no role", "GW15: P1"]


def test_lost_since_is_the_start_of_the_final_absence():
    # g = 14, reference = the GW11 fetch (P1): he is out since GW14, not since the earlier GW12 dip
    r = sp.analyse(fetches((10, {"a": (1, None, None)}), (11, {"a": (1, None, None)}),
                           (12, {"a": NONE}), (13, {"a": (1, None, None)}), (14, {"a": NONE})))
    assert r["players"]["a"]["lost"] == {"P1": 14}


def test_fetches_without_a_gameweek_are_ignored_and_order_3_is_not_a_role():
    rows = fetches((10, {"a": NONE}), (13, {"a": (3, None, None)}))
    rows += [row(9, None, "a", 1, 1, 1)]                  # newest fetch, no gameweek
    r = sp.analyse(rows)
    assert r["gameweek"] == 13 and r["players"]["a"]["current"] == []
    assert sp.analyse([row(1, None, "a", 1)]) is None


def test_badges_and_tooltip():
    b = sp.badges({"current": ["P1"], "new": {"P1": 14}, "lost": {"C1": 14}, "history": []})
    assert [(x["label"], x["state"], x["since"]) for x in b] == [("P1", "new", 14), ("C1", "lost", 14)]
    assert "penalty taker's xG includes his penalties" in b[0]["tip"]
    assert sp.badges(None) == []


# --- the live path and the reparse ------------------------------------------------------------

def _bootstrap():
    return json.loads(FIXTURE.read_text())


def _count(c):
    return c.execute("SELECT COUNT(*) FROM set_piece_orders").fetchone()[0]


@pytest.fixture
def conn(dsn, monkeypatch):
    c = db.connect(dsn)
    db.init_db(c)
    monkeypatch.setattr(fpl_source, "load_config", lambda: {"current_season": S})
    return c


def test_live_path_keys_rows_on_the_given_fetched_at(conn):
    r = fpl_source.ingest_snapshot(conn, _bootstrap(), "2026-09-01T08:00:00+00:00")
    assert r["set_pieces"] == 3 and _count(conn) == 3
    assert {x[0] for x in conn.execute("SELECT fetched_at FROM set_piece_orders")} == {
        "2026-09-01T08:00:00+00:00"}
    fpl_source.ingest_snapshot(conn, _bootstrap(), "2026-09-01T08:00:00+00:00")
    assert _count(conn) == 3                                       # same key: no duplicates


def test_live_path_failure_keeps_the_snapshot(conn, monkeypatch):
    def boom(bootstrap, season, fetched_at):
        conn.execute("SELECT * FROM no_such_table")
    monkeypatch.setattr(fpl_source.players, "set_piece_rows", boom)
    r = fpl_source.ingest_snapshot(conn, _bootstrap(), "t")
    assert r["set_pieces"] == 0 and r["snapshots"] > 0
    assert conn.execute("SELECT COUNT(*) FROM player_snapshots").fetchone()[0] == r["snapshots"]
    conn.execute("SELECT 1")                                       # connection usable again


def test_live_path_without_fetched_at_stores_nothing_but_the_snapshot(conn, caplog):
    r = fpl_source.ingest_snapshot(conn, _bootstrap(), None)
    assert r["set_pieces"] == 0 and _count(conn) == 0 and r["snapshots"] > 0
    assert "no fetched_at" in caplog.text


def test_reparse_is_repeatable_skips_other_seasons_and_counts_missing_files(
        conn, tmp_path, monkeypatch):
    monkeypatch.setattr(fpl_source, "PROJECT_ROOT", tmp_path)

    def archive(name, body, fetched_at, status=200):
        if body is not None:
            with gzip.open(tmp_path / name, "wt") as fh:
                json.dump(body, fh)
        conn.execute("INSERT INTO raw_fetches (url, source, fetched_at, http_status, path)"
                     " VALUES ('https://x/api/bootstrap-static/', 'fpl', %s, %s, %s)",
                     (fetched_at, status, name))

    old = _bootstrap()
    for e in old["events"]:
        e["deadline_time"] = e["deadline_time"].replace("2026", "2025")
    archive("a.json.gz", _bootstrap(), "2026-09-01T08:00:00+00:00")
    archive("b.json.gz", _bootstrap(), "2026-09-02T08:00:00+00:00")
    archive("old.json.gz", old, "2025-09-02T08:00:00+00:00")           # another season
    archive("gone.json.gz", None, "2026-09-03T08:00:00+00:00")         # file missing
    archive("bad.json.gz", _bootstrap(), "2026-09-04T08:00:00+00:00", status=500)
    first = fpl_source.reparse_set_pieces(conn)
    assert first == {"season": S, "per_gameweek": {2: 2}, "missing_files": 1, "other_season": 1}
    assert _count(conn) == 6
    fpl_source.reparse_set_pieces(conn)
    assert _count(conn) == 6                                           # twice: same rows
    # a live fetch of the same bootstrap writes the same keys as the reparse
    fpl_source.ingest_snapshot(conn, _bootstrap(), "2026-09-01T08:00:00+00:00")
    assert _count(conn) == 6


# --- pages and the transfers command, with and without data -----------------------------------

@pytest.fixture
def web_dsn(dsn):
    c = db.connect(dsn)
    db.init_db(c)
    db.upsert(c, "teams", [{"season": S, "fpl_team_id": 1, "name": "Arsenal", "short_name": "ARS"}],
              key=["season", "fpl_team_id"])
    db.upsert(c, "players", [{"opta_code": "p1", "web_name": "Saka", "first_name": "Bukayo",
                              "second_name": "Saka", "position": "MID", "fpl_team_id": 1}],
              key=["opta_code"])
    db.upsert(c, "season_players", [{"season": S, "opta_code": "p1", "position": "MID",
                                     "fpl_team_id": 1}], key=["season", "opta_code"])
    c.close()
    return dsn


def test_pages_render_with_no_table_and_with_an_empty_one(web_dsn):
    client = TestClient(create_app(web_dsn, season=S))
    c = db.connect(web_dsn)
    c.execute("DROP TABLE set_piece_orders")
    c.commit()
    assert queries.set_piece_view(c, S) is None
    for _ in range(2):                                                 # first: no table, then empty
        for url in ("/player/p1", "/risers"):
            r = client.get(url)
            assert r.status_code == 200 and "Set pieces" not in r.text and "line-through" not in r.text
        db.init_db(c)                                                  # recreates it, empty
        assert queries.set_piece_view(c, S) is None


def test_player_page_shows_badges_history_and_the_gap(web_dsn):
    c = db.connect(web_dsn)
    db.upsert(c, "set_piece_orders", [
        {"fetched_at": "2026-09-11T08:00:00+00:00", "season": S, "gameweek": 3, "opta_code": "p1",
         "penalties_order": None, "corners_order": None, "direct_fk_order": None},
        {"fetched_at": "2026-11-26T08:00:00+00:00", "season": S, "gameweek": 11, "opta_code": "p1",
         "penalties_order": 1, "corners_order": 2, "direct_fk_order": None},
        {"fetched_at": "2026-12-10T08:00:00+00:00", "season": S, "gameweek": 15, "opta_code": "p1",
         "penalties_order": 2, "corners_order": 2, "direct_fk_order": None},
    ], key=["fetched_at", "opta_code"])
    c.close()
    client = TestClient(create_app(web_dsn, season=S))
    page = client.get("/player/p1").text
    assert "GW11: P1, C2 · GW15: P2, C2" in page
    assert "no saved data for GW4-10" in page
    assert "P2" in page and "line-through" in page                    # P1 lost since GW15
    # Risers renders the same data without error (nobody qualifies in this tiny database)
    assert client.get("/risers").status_code == 200


def test_transfers_line_adds_sp_only_when_there_is_something_to_show():
    from real_fpl import cli

    assert cli._sp({"set_pieces": ""}) == "" and cli._sp({}) == ""     # no table / no role
    assert cli._sp({"set_pieces": "P1* C2"}) == " SP P1* C2"


def test_risers_macro_marks_new_and_lost_roles():
    from real_fpl.web.app import templates

    b = sp.badges({"current": ["P1"], "new": {"P1": 14}, "lost": {"C1": 14}, "history": []})
    html = templates.env.from_string(
        '{% from "_macros.html" import sp_badges %}{{ sp_badges(b) }}').render(b=b)
    assert "new P1 since GW14" in html and "line-through" in html and "C1" in html


# --- 007a: has_role, first_choice, spacing -----------------------------------------------------

def _info(current=(), lost=()):
    return {"current": list(current), "new": {}, "lost": {x: 14 for x in lost}, "history": []}


def test_has_role():
    assert sp.has_role(_info(["P1"]), "penalties") and sp.has_role(_info(["P1"]), "any")
    assert sp.has_role(_info(["P2"]), "penalties")                      # second choice counts
    assert not sp.has_role(_info([], lost=["P1"]), "penalties")         # a lost role doesn't
    assert not sp.has_role(_info([], lost=["P1"]), "any")
    assert not sp.has_role(_info(["C1"]), "penalties") and sp.has_role(_info(["C1"]), "corners")
    assert sp.has_role(_info(["F2"]), "free_kicks") and not sp.has_role(_info(["F2"]), "corners")
    assert not sp.has_role(None, "any") and not sp.has_role(_info(["P1"]), "nonsense")


def test_first_choice_only():
    assert sp.first_choice(_info(["P1", "C2", "F1"])) == "P1 F1"
    assert sp.first_choice(_info(["C2"])) == "" and sp.first_choice(None) == ""


def test_macro_puts_a_space_between_badges():
    from real_fpl.web.app import templates

    b = sp.badges(_info(["P1", "C2"]))
    html = templates.env.from_string(
        '{% from "_macros.html" import sp_badges %}{{ sp_badges(b) }}').render(b=b)
    assert "</span> <span" in html and "</span><span" not in html
