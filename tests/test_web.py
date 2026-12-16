"""Web UI tests: queries directly, and each page through FastAPI's TestClient.

TestClient calls the app in-process -- no server, no port, no browser -- and
returns the HTML the browser would have got. The database is a tiny one built
here, never the real one.
"""

from __future__ import annotations

import psycopg
import pytest
from fastapi.testclient import TestClient

from real_fpl import db
from real_fpl.web import queries
from real_fpl.web.app import create_app

SEASON = "2026-27"


@pytest.fixture
def web_dsn(dsn):
    path = dsn
    c = db.connect(path)
    db.init_db(c)
    db.upsert(c, "teams", [
        {"season": SEASON, "fpl_team_id": 1, "name": "Arsenal", "short_name": "ARS"},
        {"season": SEASON, "fpl_team_id": 2, "name": "Liverpool", "short_name": "LIV"},
        {"season": "2025-26", "fpl_team_id": 7, "name": "Chelsea", "short_name": "CHE"},
    ], key=["season", "fpl_team_id"])
    db.upsert(c, "players", [
        {"opta_code": "p1", "web_name": "Saka", "first_name": "Bukayo", "second_name": "Saka",
         "position": "MID", "fpl_team_id": 1},
        {"opta_code": "p2", "web_name": "Salah", "first_name": "Mohamed", "second_name": "Salah",
         "position": "MID", "fpl_team_id": 2},
        {"opta_code": "p3", "web_name": "Raya", "first_name": "David", "second_name": "Raya",
         "position": "GKP", "fpl_team_id": 1},
    ], key=["opta_code"])
    db.upsert(c, "season_players", [
        {"season": SEASON, "opta_code": "p1", "position": "MID", "fpl_team_id": 1},
        {"season": SEASON, "opta_code": "p2", "position": "MID", "fpl_team_id": 2},
        {"season": SEASON, "opta_code": "p3", "position": "GKP", "fpl_team_id": 1},
        # Last season p1 was at a different club: the player page must say so.
        {"season": "2025-26", "opta_code": "p1", "position": "MID", "fpl_team_id": 7},
    ], key=["season", "opta_code"])
    # db.append takes its column list from the first row, so every row carries
    # the same keys.
    snap = {"season": SEASON, "gameweek": 3, "form": 5.0, "selected_by_percent": 10.0,
            "chance_of_playing_next_round": None, "news": None}
    old, new = "2026-09-01T08:00:00+00:00", "2026-09-02T08:00:00+00:00"
    db.append(c, "player_snapshots", [
        # An older snapshot with a different price: only the latest may show.
        {**snap, "snapshot_ts": old, "opta_code": "p1", "now_cost": 95, "total_points": 10,
         "status": "a"},
        {**snap, "snapshot_ts": new, "opta_code": "p1", "now_cost": 100, "total_points": 20,
         "status": "a"},
        {**snap, "snapshot_ts": new, "opta_code": "p2", "now_cost": 130, "total_points": 30,
         "status": "d", "chance_of_playing_next_round": 75, "news": "Knock"},
        {**snap, "snapshot_ts": new, "opta_code": "p3", "now_cost": 55, "total_points": 15,
         "status": "a"},
    ])
    gw = {"minutes": 90, "goals_scored": 0, "assists": 0, "bonus": 0}
    db.upsert(c, "player_gw", [
        {**gw, "season": SEASON, "gameweek": 1, "opta_code": "p1", "fpl_fixture_id": 1,
         "opponent_team": 2, "was_home": 1, "total_points": 8, "value": 100},
        # A double gameweek: two matches in GW2.
        {**gw, "season": SEASON, "gameweek": 2, "opta_code": "p1", "fpl_fixture_id": 3,
         "opponent_team": 2, "was_home": 0, "total_points": 2, "value": 100},
        {**gw, "season": SEASON, "gameweek": 2, "opta_code": "p1", "fpl_fixture_id": 4,
         "opponent_team": 2, "was_home": 1, "total_points": 6, "value": 100},
        {**gw, "season": "2025-26", "gameweek": 1, "opta_code": "p1", "fpl_fixture_id": 9,
         "opponent_team": None, "was_home": 1, "total_points": 3, "value": 90},
    ], key=["season", "gameweek", "opta_code", "fpl_fixture_id"])
    db.upsert(c, "fixtures", [
        {"season": SEASON, "fpl_fixture_id": 10, "gameweek": 4, "team_h": 1, "team_a": 2,
         "team_h_difficulty": 4, "team_a_difficulty": 3, "finished": 0,
         "kickoff_utc": "2026-09-10T15:00:00Z"},
        {"season": SEASON, "fpl_fixture_id": 11, "gameweek": 5, "team_h": 2, "team_a": 1,
         "team_h_difficulty": 2, "team_a_difficulty": 5, "finished": 0,
         "kickoff_utc": "2026-09-17T15:00:00Z"},
        {"season": SEASON, "fpl_fixture_id": 12, "gameweek": 5, "team_h": 1, "team_a": 2,
         "team_h_difficulty": 4, "team_a_difficulty": 3, "finished": 0,
         "kickoff_utc": "2026-09-20T15:00:00Z"},
    ], key=["season", "fpl_fixture_id"])
    c.close()
    return path


def _many(c, sql, rows):
    with c.cursor() as cur:
        cur.executemany(sql, rows)


@pytest.fixture
def conn(web_dsn):
    c = db.connect(web_dsn)
    yield c
    c.close()


@pytest.fixture
def client(web_dsn):
    return TestClient(create_app(web_dsn, season=SEASON))


# --- queries ---------------------------------------------------------------

def test_latest_players_uses_only_newest_snapshot(conn):
    rows = queries.latest_players(conn, SEASON)
    assert [r["web_name"] for r in rows] == ["Salah", "Saka", "Raya"]  # points desc
    saka = next(r for r in rows if r["opta_code"] == "p1")
    assert saka["price"] == 10.0 and saka["total_points"] == 20


def test_latest_players_filters(conn):
    assert [r["web_name"] for r in queries.latest_players(conn, SEASON, pos="GKP")] == ["Raya"]
    assert [r["web_name"] for r in queries.latest_players(conn, SEASON, team=2)] == ["Salah"]
    assert [r["web_name"] for r in queries.latest_players(conn, SEASON, q="bukayo")] == ["Saka"]
    assert {r["web_name"] for r in queries.latest_players(conn, SEASON, max_price=10.0)} == {
        "Saka", "Raya"}


def test_unknown_sort_falls_back_to_default(conn):
    # A sort key that isn't whitelisted must never reach the SQL.
    rows = queries.latest_players(conn, SEASON, sort="1; DROP TABLE players")
    assert [r["web_name"] for r in rows] == ["Salah", "Saka", "Raya"]


def test_null_values_sort_last_in_both_directions(web_dsn):
    """Engines disagree on where NULLs sort by default, so the players page
    must keep "no value" at the bottom either way (and not depend on the engine's default)."""
    c = db.connect(web_dsn)
    db.upsert(c, "players", [{"opta_code": "p4", "web_name": "Nullman", "first_name": "N",
                              "second_name": "M", "position": "MID", "fpl_team_id": 1}],
              key=["opta_code"])
    db.upsert(c, "season_players", [{"season": SEASON, "opta_code": "p4", "position": "MID",
                                     "fpl_team_id": 1}], key=["season", "opta_code"])
    db.append(c, "player_snapshots", [{"season": SEASON, "gameweek": 3, "form": None,
                                       "selected_by_percent": 1.0, "snapshot_ts": "2026-09-02T08:00:00+00:00",
                                       "opta_code": "p4", "now_cost": 45, "total_points": 0, "status": "a"}])
    for desc in (True, False):
        names = [r["web_name"] for r in queries.latest_players(c, SEASON, sort="form", desc=desc)]
        assert names[-1] == "Nullman", (desc, names)
    c.close()


def test_double_gameweek_sums_points_in_chart_series(conn):
    series = queries.per_gameweek_series(queries.player_gameweeks(conn, "p1", SEASON))
    assert series == {"gameweeks": [1, 2], "points": [8, 8], "price": [10.0, 10.0]}


def test_season_context_is_the_club_at_the_time(conn):
    assert queries.player_season_context(conn, "p1", "2025-26")["team"] == "Chelsea"


def test_fixture_grid_shows_both_sides_and_doubles(conn):
    grid = queries.fixture_grid(conn, SEASON, from_gw=4, n_gw=2)
    ars = next(r for r in grid["rows"] if r["short_name"] == "ARS")
    gw4, gw5 = ars["cells"]
    assert gw4 == [{"opponent": "LIV", "venue": "H", "difficulty": 4}]
    assert [(f["venue"], f["difficulty"]) for f in gw5] == [("A", 5), ("H", 4)]
    assert queries.next_gameweek(conn, SEASON) == 4


# --- pages -----------------------------------------------------------------

def test_players_page(client):
    r = client.get("/players")
    assert r.status_code == 200
    assert "<html" in r.text and "Salah" in r.text and "Doubtful 75%" in r.text


def test_htmx_request_gets_only_the_table(client):
    r = client.get("/players?pos=GKP", headers={"HX-Request": "true"})
    assert r.status_code == 200
    assert "<html" not in r.text
    assert "Raya" in r.text and "Salah" not in r.text


def test_empty_form_fields_are_ignored(client):
    # A submitted form sends team= and max_price= as empty strings.
    r = client.get("/players?q=&pos=&team=&max_price=&sort=bogus")
    assert r.status_code == 200 and "Saka" in r.text


def test_player_page(client):
    r = client.get("/player/p1")
    assert r.status_code == 200 and "Bukayo Saka" in r.text
    r = client.get("/player/p1?season=2025-26")
    assert "Chelsea" in r.text


def test_unknown_player_is_404(client):
    assert client.get("/player/nope").status_code == 404


def test_fixtures_page(client):
    r = client.get("/fixtures")
    assert r.status_code == 200 and "LIV (H)" in r.text and "fdr-5" in r.text


def test_connection_is_read_only(web_dsn):
    c = db.connect(web_dsn, readonly=True)
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        c.execute("DELETE FROM teams")


# --- predictions (contract in CLAUDE.md) ------------------------------------
# The model hasn't written any yet, so these build fake rows matching the
# contract. predictions_gw is a view on the model side; here it is a plain
# table with the same columns, which is all a reader can see anyway.

@pytest.fixture
def pred_db(web_dsn):
    c = db.connect(web_dsn)
    c.execute("""
        CREATE TABLE predictions (
            season TEXT NOT NULL, opta_code TEXT NOT NULL, decision_gw INTEGER NOT NULL,
            fpl_fixture_id INTEGER NOT NULL, gameweek INTEGER NOT NULL, horizon INTEGER NOT NULL,
            pred_points DOUBLE PRECISION NOT NULL, model_version TEXT NOT NULL, created_at TEXT NOT NULL,
            PRIMARY KEY (season, opta_code, decision_gw, fpl_fixture_id, model_version));
        CREATE TABLE predictions_gw (
            season TEXT, opta_code TEXT, decision_gw INTEGER, gameweek INTEGER,
            model_version TEXT, pred_points DOUBLE PRECISION, n_fixtures INTEGER);
    """)
    old, new = "2026-09-01T00:00:00Z", "2026-09-02T00:00:00Z"
    _many(c,
        "INSERT INTO predictions VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
        [
            # The baseline is older: the newer trees_v1 must win.
            (SEASON, "p1", 4, 10, 4, 0, 9.9, "baseline_last4", old),
            (SEASON, "p1", 3, 99, 3, 0, 1.0, "trees_v1", new),   # superseded decision_gw
            (SEASON, "p1", 4, 10, 4, 0, 4.26, "trees_v1", new),
        ],
    )
    _many(c,
        "INSERT INTO predictions_gw VALUES (%s,%s,%s,%s,%s,%s,%s)",
        [
            (SEASON, "p1", 4, 4, "baseline_last4", 9.9, 1),
            (SEASON, "p1", 3, 3, "trees_v1", 1.0, 1),
            (SEASON, "p1", 4, 4, "trees_v1", 4.26, 1),
            (SEASON, "p1", 4, 5, "trees_v1", 10.04, 2),
            (SEASON, "p1", 4, 6, "trees_v1", 0.0, 0),
            (SEASON, "p2", 4, 4, "trees_v1", 7.0, 2),
        ],
    )
    c.commit()
    c.close()
    return web_dsn


def _add_if_plays(path):
    """Give pred_db the task-010 column, with two-part S for p1 only."""
    c = db.connect(path)
    c.execute("ALTER TABLE predictions_gw ADD COLUMN pred_points_if_plays DOUBLE PRECISION")
    _many(c,
        "INSERT INTO predictions_gw VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
        [(SEASON, "p1", 4, 4, "two_part_v1_avail", 1.0, 1, 6.7),
         (SEASON, "p1", 4, 5, "two_part_v1_avail", 2.0, 2, 12.3),
         (SEASON, "p1", 4, 6, "two_part_v1_avail", 0.0, 0, None)])
    c.commit()
    c.close()


def test_if_plays_dashes_without_the_column(pred_db):
    # pred_db's predictions_gw has no pred_points_if_plays: a not-yet-rebuilt DB.
    client = TestClient(create_app(pred_db, season=SEASON))
    player = client.get("/player/p1")
    assert player.status_code == 200 and "if he plays: –" in player.text
    page = client.get("/predictions")
    assert page.status_code == 200 and "if he plays" in page.text


def test_if_plays_shown_when_present_and_dash_when_missing(pred_db):
    _add_if_plays(pred_db)
    client = TestClient(create_app(pred_db, season=SEASON))
    player = client.get("/player/p1").text
    assert "if he plays: 6.7" in player and "if he plays: 12.3" in player
    assert "if he plays: –" in player                      # blank GW6
    page = client.get("/predictions").text
    assert "6.7" in page and "12.3" in page
    c = db.connect(pred_db)
    live = queries.live_predictions(c, SEASON)
    t = queries.predictions_table(c, SEASON, live)
    salah = next(r for r in t["rows"] if r["web_name"] == "Salah")
    assert salah["cells"][0]["if_plays"] is None           # no two-part row for him
    c.close()


def test_no_predictions_yet(conn, client):
    assert queries.live_predictions(conn, SEASON) is None
    assert "No predictions yet" in client.get("/players").text
    assert "No predictions yet" in client.get("/player/p1").text


def test_live_predictions_pick_newest_model_and_latest_gw(pred_db):
    c = db.connect(pred_db)
    live = queries.live_predictions(c, SEASON)
    assert (live["model_version"], live["decision_gw"]) == ("trees_v1", 4)
    rows = queries.latest_players(c, SEASON, pred=live, sort="pred")
    assert [(r["web_name"], r["pred_points"]) for r in rows] == [
        ("Salah", 7.0), ("Saka", 4.26), ("Raya", None)]  # unpredicted player last
    assert [r["n_fixtures"] for r in queries.player_predictions(c, "p1", SEASON, live)] == [1, 2, 0]
    c.close()


def test_predictions_shown_to_one_decimal(pred_db):
    client = TestClient(create_app(pred_db, season=SEASON))
    page = client.get("/players").text
    assert "Pred GW4" in page and "4.3" in page and "DGW" in page
    player = client.get("/player/p1").text
    assert "10.0" in player and "Double GW" in player and "Blank GW" in player


def test_missing_table_means_refreshing_not_crash(web_dsn):
    # Simulates the model worktree mid-rebuild, or pull-db.sh swapping the file.
    c = db.connect(web_dsn)
    c.execute("DROP TABLE fixtures")
    c.commit()
    c.close()
    r = TestClient(create_app(web_dsn, season=SEASON)).get("/fixtures")
    assert r.status_code == 503 and "refreshing" in r.text



# --- home, about, team colours ------------------------------------------------

def test_home_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Real FPL" in r.text and "In form" in r.text
    assert "Knock" in r.text  # Salah's news
    assert 'href="#kit-LIV"' in r.text  # Liverpool's shirt icon
    assert 'id="kit-LIV"' in r.text    # ...and the sprite it points at


def test_about_renders_readme(client):
    r = client.get("/about")
    assert r.status_code == 200
    assert "<h1>real_fpl</h1>" in r.text
    # The diagram is handed to mermaid.js, not shown as a code block.
    assert '<pre class="mermaid">' in r.text


def test_unknown_team_gets_fallback_kit():
    from real_fpl.web.teams import FALLBACK, kit_id, team_style
    assert kit_id("XYZ") == kit_id(None) == "kit-none"
    assert FALLBACK.body in team_style("XYZ")


def test_every_kit_is_distinct():
    # The whole point of kits over colours: no two clubs may look identical.
    from real_fpl.web.teams import KITS
    looks = [(k.body, k.sleeves, k.stripes, k.trim) for k in KITS.values()]
    assert len(set(looks)) == len(looks)


def test_players_fragment_carries_chart_data(client):
    r = client.get("/players?pos=GKP", headers={"HX-Request": "true"})
    assert 'id="value-data"' in r.text and '"name": "Raya"' in r.text
    assert '"name": "Salah"' not in r.text  # filtered out of the chart too


def test_predictions_page_empty_state(client):
    r = client.get("/predictions")
    assert r.status_code == 200 and "No predictions yet" in r.text


def test_predictions_page_table(pred_db):
    client = TestClient(create_app(pred_db, season=SEASON))
    r = client.get("/predictions")
    assert r.status_code == 200 and "trees_v1 (newest)" in r.text
    # Saka: 4.26 + 10.04 + 0.0 = 14.3 over GW4-6, at £10.0m.
    assert "14.3" in r.text and "1.43" in r.text and "blank" in r.text
    # The older model is still selectable, and shows its own numbers.
    old = client.get("/predictions?model=baseline_last4")
    assert "9.9" in old.text


def test_predictions_table_pivot(pred_db):
    c = db.connect(pred_db)
    live = queries.live_predictions(c, SEASON)
    t = queries.predictions_table(c, SEASON, live)
    saka = next(r for r in t["rows"] if r["web_name"] == "Saka")
    assert t["gameweeks"] == [4, 5, 6]
    assert [cell["n"] for cell in saka["cells"]] == [1, 2, 0]
    assert saka["total"] == pytest.approx(14.30)  # full precision, not rounded
    salah = next(r for r in t["rows"] if r["web_name"] == "Salah")
    assert salah["cells"][1] is None  # no row for GW5: shown as a dash
    c.close()


# --- my team (CLAUDE.md, "Contract: entry") -----------------------------------
# Fake entry id 1: a real manager's id never goes into committed files.



def _add_team(path):
    # The entry tables come from db.init_db (the real schema, created by the
    # web_dsn fixture), so the test can't drift from what the server writes.
    c = db.connect(path)
    _many(c,
        "INSERT INTO entry_picks (season, entry_id, gameweek, opta_code, fpl_element_id, slot,"
        " multiplier, is_captain, is_vice_captain) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
        [
            # An older gameweek's picks: must be ignored in favour of GW2.
            (SEASON, 1, 1, "p2", 22, 1, 2, 1, 0),
            (SEASON, 1, 2, "p3", 33, 1, 1, 0, 0),    # GKP
            (SEASON, 1, 2, "p1", 11, 2, 2, 1, 0),    # MID, captain
            (SEASON, 1, 2, None, 999, 3, 1, 0, 0),   # element the server couldn't map
            (SEASON, 1, 2, "p2", 22, 12, 0, 0, 1),   # bench, vice-captain
        ],
    )
    c.execute(
        "INSERT INTO entry_gw VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
        (SEASON, 1, 2, 30, 95, 123456, 15, 1002, 1, 4, 6, None),
    )
    c.commit()
    c.close()


def test_team_page_empty_state(client):
    r = client.get("/team")
    assert r.status_code == 200 and "No team yet" in r.text


def test_my_team_latest_gameweek_and_captaincy(web_dsn):
    _add_team(web_dsn)
    c = db.connect(web_dsn)
    squad = queries.my_team(c, SEASON, pred=None)
    assert squad["gameweek"] == 2 and squad["entry_id"] == 1
    assert [p["web_name"] for p in squad["picks"]] == ["Raya", "Saka", "#999", "Salah"]
    assert [p["web_name"] for p in squad["bench"]] == ["Salah"]
    # GKP line first, then MIDs; the unmapped pick still gets a place.
    assert [[p["web_name"] for p in line] for line in squad["lines"] if line] == [
        ["Raya"], ["Saka"], ["#999"]]
    saka = squad["picks"][1]
    assert saka["gw_points"] == 8  # double gameweek: 2 + 6
    assert squad["picks"][2]["opta_code"] is None
    assert squad["expected_next"] is None  # no predictions table
    c.close()


def test_team_page_with_predictions(pred_db):
    _add_team(pred_db)
    client = TestClient(create_app(pred_db, season=SEASON))
    r = client.get("/team")
    assert r.status_code == 200
    assert "£100.2m" in r.text and "£1.5m" in r.text and "123,456" in r.text
    # Saka is captain: his 8 GW2 points show as 16 on the pitch.
    assert "16 pts" in r.text
    # Expected next GW = Saka 4.26 x 2 (captain); Raya has no prediction.
    assert "8.5" in r.text
    # GW2 has no unfinished fixtures in the test data, so it isn't "live".
    assert ">live<" not in r.text
    # The unmapped pick shows by element id, without a link to /player/None.
    assert "#999" in r.text and "/player/None" not in r.text


def test_live_gameweek_shows_dashes_not_zeros(web_dsn):
    _add_team(web_dsn)
    c = db.connect(web_dsn)
    # GW2 still has a match to play, and GW1's summary exists.
    c.execute("INSERT INTO fixtures (season, fpl_fixture_id, gameweek, team_h, team_a, finished)"
              " VALUES (%s, 50, 2, 1, 2, 0)", (SEASON,))
    c.execute("INSERT INTO entry_gw (season, entry_id, gameweek, points) VALUES (%s, 1, 1, 41)",
              (SEASON,))
    c.commit()
    c.close()
    r = TestClient(create_app(web_dsn, season=SEASON)).get("/team")
    assert ">live<" in r.text and "GW1 points" in r.text and ">41<" in r.text
    assert "– pts" in r.text  # Raya has no GW2 match row yet


def test_stats_page(client):
    r = client.get("/stats")
    assert r.status_code == 200 and 'id="stats-data"' in r.text
    # One qualifying player (Saka, 270 min) can't support a fit; the page says so.
    assert "Too few players" in r.text
    # Bad inputs fall back instead of erroring.
    assert client.get("/stats?season=1999-00&pos=XX&min_minutes=abc").status_code == 200


def test_squad_codes_is_the_newest_squad(web_dsn):
    assert queries.squad_codes(db.connect(web_dsn), SEASON) == set()
    _add_team(web_dsn)
    # GW2's mapped picks only: GW1's are older, and the unmapped one has no code.
    assert queries.squad_codes(db.connect(web_dsn), SEASON) == {"p1", "p2", "p3"}


def test_stats_highlight_mine_needs_a_team(web_dsn):
    client = TestClient(create_app(web_dsn, season=SEASON))
    # No team stored: "mine" falls back to best, and the option isn't offered.
    r = client.get("/stats?hl=mine")
    assert '"hl": "best"' in r.text and 'value="mine"' not in r.text
    _add_team(web_dsn)
    r = client.get("/stats?hl=mine")
    assert '"hl": "mine"' in r.text and 'value="mine"' in r.text


def test_team_page_has_verdicts(web_dsn):
    _add_team(web_dsn)
    r = TestClient(create_app(web_dsn, season=SEASON)).get("/team")
    assert "How each player is doing" in r.text
    # Only Saka has 270+ minutes in the fixture, and he's the lone MID: he
    # gets a row of numbers, the rest are "too little to judge".
    assert "too little to judge" in r.text


def test_auto_subs_marked_on_my_team(web_dsn):
    _add_team(web_dsn)
    c = db.connect(web_dsn)
    assert all(not p["sub_in"] and not p["sub_out"]
               for p in queries.my_team(c, SEASON, pred=None)["picks"])
    # Raya (element 33) didn't play; Salah (22) came off the bench.
    c.execute("INSERT INTO entry_auto_subs VALUES (%s, 1, 2, 33, 22, 'p3', 'p2')", (SEASON,))
    c.commit()
    by_name = {p["web_name"]: p for p in queries.my_team(c, SEASON, pred=None)["picks"]}
    assert by_name["Raya"]["sub_out"] and by_name["Salah"]["sub_in"]
    assert not by_name["Saka"]["sub_in"] and not by_name["Saka"]["sub_out"]
    c.close()
    r = TestClient(create_app(web_dsn, season=SEASON)).get("/team")
    assert "subbed on" in r.text and "subbed off" in r.text


def test_my_team_works_without_auto_subs_table(web_dsn):
    # A database from before the table existed (e.g. a laptop copy pulled
    # before the server ran the new code) must still render the team.
    _add_team(web_dsn)
    c = db.connect(web_dsn)
    c.execute("DROP TABLE entry_auto_subs")
    c.commit()
    c.close()
    r = TestClient(create_app(web_dsn, season=SEASON)).get("/team")
    assert r.status_code == 200 and "subbed" not in r.text


def test_player_photos_come_from_config_with_a_fallback(client):
    from real_fpl.web.app import PHOTO_URLS, _photo_urls

    assert _photo_urls(None) == []
    urls = _photo_urls("p223094")
    assert len(urls) == len(PHOTO_URLS) >= 2
    # The "p" is stripped once; templates that want it put it back in the URL.
    assert all("223094" in u and "pp223094" not in u for u in urls)
    r = client.get("/player/p1")
    # First URL in src, the rest queued for the onerror fallback.
    assert f'src="{_photo_urls("p1")[0]}"' in r.text and "data-next=" in r.text
    assert 'class="photo avatar"' in client.get("/players").text


def test_upcoming_gameweek_is_by_the_clock(conn):
    from datetime import datetime, timezone

    def at(day):
        return queries.upcoming_gameweek(conn, SEASON, datetime(2026, 9, day, tzinfo=timezone.utc))

    assert at(1) == 4      # nothing kicked off yet
    assert at(12) == 5     # GW4 started (10th); GW5's first match is the 17th
    assert at(18) is None  # GW5 started too, and the test season has no GW6


def test_player_fixtures_doubles_blanks_and_predictions(pred_db):
    c = db.connect(pred_db)
    pred = queries.live_predictions(c, SEASON)        # trees_v1, decision GW4
    fx = queries.player_fixtures(c, SEASON, {"p1", "nobody"}, 4, n=3, pred=pred)
    assert set(fx) == {"p1"}                          # unknown player: no row, not blanks
    gw4, gw5, gw6 = fx["p1"]
    assert [(f["opponent"], f["venue"], f["difficulty"], f["pred"]) for f in gw4["fixtures"]] \
        == [("LIV", "H", 4, 4.26)]
    # Double gameweek: two matches, in kickoff order, each from p1's side.
    assert [(f["venue"], f["difficulty"]) for f in gw5["fixtures"]] == [("A", 5), ("H", 4)]
    assert all(f["pred"] is None for f in gw5["fixtures"])  # no row for those fixtures
    assert gw6 == {"gameweek": 6, "fixtures": []}             # blank gameweek
    # Without predictions, fixtures still come back.
    assert queries.player_fixtures(c, SEASON, ["p1"], 4, n=1)["p1"][0]["fixtures"][0]["pred"] is None


def test_team_page_fixture_columns(pred_db, monkeypatch):
    _add_team(pred_db)
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    r = TestClient(create_app(pred_db, season=SEASON)).get("/team")
    assert ">GW4<" in r.text and ">GW5<" in r.text and ">GW8<" in r.text
    assert "Pred 3 GW" not in r.text and "fdr-4" in r.text and ">4.3<" in r.text
    assert "out of date" not in r.text
    # A week later the predictions (made before GW4) no longer cover what's next.
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 5)
    r = TestClient(create_app(pred_db, season=SEASON)).get("/team")
    assert "out of date" in r.text and "refresh-predict.sh" in r.text


def test_easiest_teams_sums_ease_so_doubles_count(conn):
    # GW4: ARS (1) at home to LIV, difficulty 4 -> ease 2; LIV (2) difficulty 3 -> ease 3.
    # GW5 is a double: ARS gets 5 and 4 (ease 1 + 2), LIV gets 2 and 3 (ease 4 + 3).
    top = queries.easiest_teams(conn, SEASON, 4, n=2, k=3)
    assert [(t["short_name"], t["ease"], t["n_matches"]) for t in top] == [
        ("LIV", 10, 3), ("ARS", 5, 3)]
    assert top[0]["avg_difficulty"] == pytest.approx(8 / 3)
    # Entries per gameweek, ready for the fixture chips: GW5 holds both matches.
    assert [len(e["fixtures"]) for e in top[0]["entries"]] == [1, 2]
    assert queries.easiest_teams(conn, SEASON, 4, n=2, k=1)[0]["short_name"] == "LIV"


def test_recent_minutes_skip_matches_missed_while_flagged_out(web_dsn):
    c = db.connect(web_dsn)
    gw = {"season": SEASON, "opta_code": "p2", "total_points": 2, "starts": 0,
          "goals_scored": 0, "assists": 0, "expected_goal_involvements": 0.1, "value": 130}
    db.upsert(c, "player_gw", [
        {**gw, "gameweek": 1, "fpl_fixture_id": 101, "minutes": 90, "kickoff_utc": "2026-08-20T15:00:00Z"},
        # Missed GW2 injured: flagged the day before kickoff -> not held against him.
        {**gw, "gameweek": 2, "fpl_fixture_id": 102, "minutes": 0, "kickoff_utc": "2026-08-27T15:00:00Z"},
        # Missed GW3 with no flag -> counts as not picked.
        {**gw, "gameweek": 3, "fpl_fixture_id": 103, "minutes": 0, "kickoff_utc": "2026-09-03T15:00:00Z"},
    ], key=["season", "gameweek", "opta_code", "fpl_fixture_id"])
    db.append(c, "player_snapshots", [
        {"snapshot_ts": "2026-08-26T08:00:00+00:00", "season": SEASON, "opta_code": "p2",
         "status": "i"},
        # An old flag (more than 3 days before GW3) says nothing about GW3.
        {"snapshot_ts": "2026-08-29T08:00:00+00:00", "season": SEASON, "opta_code": "p2",
         "status": "i"},
    ])
    c.commit()
    salah = {r["opta_code"]: r for r in queries.season_totals(c, SEASON)}["p2"]
    assert (salah["recent_minutes"], salah["recent_available"], salah["recent_flagged_out"]) \
        == (90, 180, 1)
    c.close()


def test_best_fixtures_page(web_dsn, monkeypatch):
    client = TestClient(create_app(web_dsn, season=SEASON))
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    r = client.get("/best-fixtures?clubs=99&pos=XX")     # bad inputs fall back
    assert r.status_code == 200
    assert "All clubs, easiest first" in r.text and "Who to buy" in r.text
    assert 'aria-current="page">Best fixtures' in r.text
    # Not on Stats any more.
    assert "Easiest fixtures" not in client.get("/stats").text
    # Season over: nothing to rank, but the page still renders.
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: None)
    assert "No fixtures left" in client.get("/best-fixtures").text


def _salah_has_played(path):
    """Salah needs a player_gw row to be in season_totals (and so on the page)."""
    c = db.connect(path)
    db.upsert(c, "player_gw", [
        {"season": SEASON, "gameweek": 1, "opta_code": "p2", "fpl_fixture_id": 1, "minutes": 90,
         "goals_scored": 0, "assists": 0, "bonus": 0, "total_points": 5, "value": 130}],
        key=["season", "gameweek", "opta_code", "fpl_fixture_id"])
    c.commit()
    c.close()


def test_best_fixtures_ranks_by_predicted_points(pred_db, monkeypatch):
    _salah_has_played(pred_db)
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    r = TestClient(create_app(pred_db, season=SEASON)).get("/best-fixtures?clubs=5")
    assert r.status_code == 200
    # Saka: 4.26 + 10.04 + 0.0; Salah (doubtful) 7.0 only in GW4. Header names the gameweeks.
    assert ">14.3<" in r.text and ">7.0<" in r.text and "GW4–6" in r.text
    assert "doubtful 75%" in r.text and "Ordered by z" not in r.text
    assert "Salah" in r.text and "Saka" in r.text


def test_best_fixtures_stale_predictions_skip_played_gameweeks(pred_db, monkeypatch):
    _salah_has_played(pred_db)
    # Predictions were made before GW4; GW4 has been played, so only GW5-6 count.
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 5)
    r = TestClient(create_app(pred_db, season=SEASON)).get("/best-fixtures?clubs=5")
    assert r.status_code == 200
    assert ">10.0<" in r.text and ">14.3<" not in r.text and "GW5–6" in r.text
    assert "out of date" in r.text
    # Nothing at or after the upcoming gameweek: fall back to z and say so.
    c = db.connect(pred_db)
    db.upsert(c, "fixtures", [
        {"season": SEASON, "fpl_fixture_id": 13, "gameweek": 7, "team_h": 1, "team_a": 2,
         "team_h_difficulty": 3, "team_a_difficulty": 3, "finished": 0,
         "kickoff_utc": "2026-10-01T15:00:00Z"}], key=["season", "fpl_fixture_id"])
    c.commit()
    c.close()
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 7)
    r = TestClient(create_app(pred_db, season=SEASON)).get("/best-fixtures?clubs=5")
    assert r.status_code == 200 and "Ordered by z" in r.text


def test_best_fixtures_without_predictions_table(web_dsn, monkeypatch):
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    r = TestClient(create_app(web_dsn, season=SEASON)).get("/best-fixtures?clubs=5")
    assert r.status_code == 200 and "Ordered by z" in r.text and "Saka" in r.text
    assert "£10.0m" in r.text and "10.0%" in r.text      # current price and ownership


def test_risers_page_and_query(web_dsn):
    c = db.connect(web_dsn)
    # Ten finished Arsenal matches; Saka (p1) was benched for the first five.
    db.upsert(c, "fixtures", [
        {"season": SEASON, "fpl_fixture_id": 100 + i, "gameweek": i, "team_h": 1, "team_a": 2,
         "finished": 1, "kickoff_utc": f"2026-10-{i:02d}T15:00:00Z"} for i in range(1, 11)
    ], key=["season", "fpl_fixture_id"])
    db.upsert(c, "player_gw", [
        {"season": SEASON, "gameweek": i, "opta_code": "p1", "fpl_fixture_id": 100 + i,
         "minutes": 90, "total_points": 7, "expected_goal_involvements": 0.4}
        for i in range(6, 11)
    ] + [
        # Liverpool's Salah played GW1-5, so those matches are settled (their stats are in)
        # even though Saka wasn't used.
        {"season": SEASON, "gameweek": i, "opta_code": "p2", "fpl_fixture_id": 100 + i,
         "minutes": 90, "total_points": 5, "expected_goal_involvements": 0.2}
        for i in range(1, 6)
    ], key=["season", "gameweek", "opta_code", "fpl_fixture_id"])
    # A snapshot taken during GW1 flags Saka injured before GW2's deadline.
    db.append(c, "player_snapshots", [
        {"snapshot_ts": "2026-08-20T08:00:00+00:00", "season": SEASON, "gameweek": 1,
         "opta_code": "p1", "status": "i"}])
    c.commit()
    c.close()
    rows = queries.risers_input(_ro(web_dsn), SEASON)
    saka = next(r for r in rows if r["code"] == "p1")
    assert len(saka["matches"]) == 10 and saka["matches"][0]["min"] == 0 and saka["matches"][-1]["g"] == 0
    assert saka["matches"][1]["status"] == "i"      # GW2 match: snapshot of gameweek 1
    assert saka["matches"][3]["status"] == "a"      # GW4 match: the gameweek-3 snapshot
    assert saka["matches"][0]["status"] is None     # no snapshot before GW1
    r = TestClient(create_app(web_dsn, season=SEASON)).get("/risers")
    assert r.status_code == 200 and "Saka" in r.text and "10.0" in r.text
    d = TestClient(create_app(web_dsn, season=SEASON)).get("/risers?pos=DEF")
    assert d.status_code == 200 and "clean-sheet" in d.text and "κ" in d.text
    assert queries.clean_sheet_kappa(_ro(web_dsn), SEASON) == 1.0     # no DEF/GKP data


def test_risers_skip_a_finished_match_whose_stats_are_not_in(web_dsn):
    """Fixture 111 is finished (fixtures refresh at every snapshot) but player_gw still holds
    only 0-minute pre-match rows: counting it would show everyone as having missed it."""
    c = db.connect(web_dsn)
    db.upsert(c, "fixtures", [
        {"season": SEASON, "fpl_fixture_id": 110 + i, "gameweek": i, "team_h": 1, "team_a": 2,
         "finished": 1, "kickoff_utc": f"2026-11-{i:02d}T15:00:00Z"} for i in (1, 2)
    ], key=["season", "fpl_fixture_id"])
    db.upsert(c, "player_gw", [
        {"season": SEASON, "gameweek": 1, "opta_code": "p1", "fpl_fixture_id": 111,
         "minutes": 90, "total_points": 6},
        {"season": SEASON, "gameweek": 2, "opta_code": "p1", "fpl_fixture_id": 112,
         "minutes": 0, "total_points": 0},
        {"season": SEASON, "gameweek": 2, "opta_code": "p2", "fpl_fixture_id": 112,
         "minutes": 0, "total_points": 0},
    ], key=["season", "gameweek", "opta_code", "fpl_fixture_id"])
    c.close()
    saka = next(r for r in queries.risers_input(_ro(web_dsn), SEASON) if r["code"] == "p1")
    assert [m["min"] for m in saka["matches"]] == [90]


def _ro(path):
    c = db.connect(path)
    return c


def test_risers_page_without_db_is_refreshing():
    # Nothing listens on port 1: the "database is down" case, which is a 503 like a rebuild.
    nowhere = "host=127.0.0.1 port=1 dbname=nope_test user=nobody connect_timeout=2"
    r = TestClient(create_app(nowhere, season=SEASON)).get("/risers")
    assert r.status_code == 503
