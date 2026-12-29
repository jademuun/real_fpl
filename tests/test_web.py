"""Web UI tests: queries directly, and each page through FastAPI's TestClient.

TestClient calls the app in-process -- no server, no port, no browser -- and
returns the HTML the browser would have got. The database is a tiny one built
here, never the real one.
"""

from __future__ import annotations

import html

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


def _rate(path, rows=None):
    """Create team_ratings (the real schema) with ARS strong in attack, LIV the reverse.

    With mu = 1 and H = 1 the venue drops out and the numbers are easy to work by hand:
      against LIV: an average club creates def_LIV = 1.5 xG -> attack 5, concedes att_LIV = 0.8
        -> defence 1 (clamped);  against ARS: creates 0.8 -> attack 10 (clamped), concedes 1.5 -> defence 6.
    """
    from real_fpl.features.model_rows import RATINGS_SCHEMA
    c = db.connect(path)
    c.execute(RATINGS_SCHEMA)
    rows = rows if rows is not None else [
        (SEASON, t_, 1, None, 1.5, 0.8, 1.0, 1.0, 0) for t_ in (1, 4)] + [
        (SEASON, t_, 2, None, 0.8, 1.5, 1.0, 1.0, 0) for t_ in (1, 4)]
    _many(c, "INSERT INTO team_ratings VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)", rows)
    c.commit()
    c.close()
    return path


@pytest.fixture
def rated_dsn(web_dsn):
    return _rate(web_dsn)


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
    assert [(f["opponent"], f["venue"]) for f in gw4] == [("LIV", "H")]
    assert [f["venue"] for f in gw5] == ["A", "H"]
    assert gw4[0]["attack"] is None and gw4[0]["number"] is None   # no team_ratings: no rating
    assert queries.next_gameweek(conn, SEASON) == 4


def test_fixture_grid_with_ratings_is_the_same_number_for_both_clubs(rated_dsn):
    c = db.connect(rated_dsn)
    grid = queries.fixture_grid(c, SEASON, from_gw=4, n_gw=2)
    ars = next(r for r in grid["rows"] if r["short_name"] == "ARS")
    liv = next(r for r in grid["rows"] if r["short_name"] == "LIV")
    # ARS meets LIV three times (attack 5, defence 1); LIV meets ARS (attack 10, defence 6)
    assert [(f["attack"], f["defence"], f["number"]) for cell in ars["cells"] for f in cell] == [(5, 1, 5)] * 3
    assert [(f["attack"], f["defence"]) for cell in liv["cells"] for f in cell] == [(10, 6)] * 3
    # only the forecast differs: ARS creates 1.5 x 1.5 against LIV, concedes 0.8 x 0.8
    f = ars["cells"][0][0]
    assert f["xg_for"] == pytest.approx(1.5 * 1.5) and f["xg_against"] == pytest.approx(0.8 * 0.8)
    assert queries.fixture_grid(c, SEASON, 4, 2, side="defence")["rows"][0]["cells"][0][0]["number"] in (1, 6)
    assert queries.fixture_grid(c, SEASON, 4, 2, side="nonsense")["side"] == "attack"
    c.close()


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
    # no team_ratings in this database: every chip is grey, the page says why, nothing crashes
    r = client.get("/fixtures")
    assert r.status_code == 200 and "LIV (H)" in r.text and "fdr-none" in r.text
    assert "haven't been built yet" in r.text and "fdr-5" not in r.text


def test_fixtures_page_switch_and_paging_keep_the_side(rated_dsn):
    client = TestClient(create_app(rated_dsn, season=SEASON))
    atk = client.get("/fixtures").text
    assert "fdr-5" in atk and "LIV (H)" in atk and "fdr-none" not in atk
    atk_t = html.unescape(atk)
    assert "away at Liverpool" in atk_t or "home to Liverpool" in atk_t
    assert "Liverpool's attack 1, defence 5 (10 = strongest)" in atk_t and "expected xG: ARS 2.2, LIV 0.6" in atk_t
    assert "Attack shows how strong the opponent's defence is" in atk_t
    assert "no rating yet" not in atk
    dfn = client.get("/fixtures?side=defence").text
    assert "fdr-6" in dfn and "fdr-1" in dfn and "fdr-5" not in dfn
    # paging keeps the side; the switch keeps the page
    assert "side=defence&start=" in dfn and "side=attack&start=" in dfn
    assert client.get("/fixtures?side=bogus").text == atk       # an invalid side is attack
    assert "side=attack&start=" in client.get("/fixtures?side=bogus&start=2").text


def test_a_club_missing_from_the_ratings_blanks_only_the_forecast(web_dsn):
    # only LIV is rated: ARS's matches (opponent LIV) have numbers but no forecast; LIV's matches
    # (opponent ARS) have no rating at all
    _rate(web_dsn, [(SEASON, 4, 2, None, 0.8, 1.5, 1.0, 1.0, 0)])
    text = TestClient(create_app(web_dsn, season=SEASON)).get("/fixtures").text
    assert "Liverpool's attack 1, defence 5" in html.unescape(text) and "no rating yet" in text
    assert "· expected xG" not in text                  # the footnote has no "·" before it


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
        [(SEASON, "p1", 4, 4, queries.IF_PLAYS_VERSION, 1.0, 1, 6.7),
         (SEASON, "p1", 4, 5, queries.IF_PLAYS_VERSION, 2.0, 2, 12.3),
         (SEASON, "p1", 4, 6, queries.IF_PLAYS_VERSION, 0.0, 0, None)])
    c.commit()
    c.close()


def test_if_plays_dashes_without_the_column(pred_db):
    # pred_db's predictions_gw has no pred_points_if_plays: a not-yet-rebuilt DB.
    client = TestClient(create_app(pred_db, season=SEASON))
    player = client.get("/player/p1")
    assert player.status_code == 200 and "if he plays: –" in player.text
    page = client.get("/predictions")
    assert page.status_code == 200 and "if he plays" in page.text


def test_predictions_wording_depends_on_the_picked_model(pred_db):
    # 003d: "if he plays" always comes from IF_PLAYS_VERSION. For that version the page says the
    # prediction is chance of playing x points if he plays; for any other version in the menu it
    # keeps saying "not a factor".
    _add_if_plays(pred_db)
    c = db.connect(pred_db)
    _many(c, "INSERT INTO predictions VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
          [(SEASON, "p1", 4, 10, 4, 0, 3.0, queries.IF_PLAYS_VERSION, "2099-01-01")])
    _many(c, "INSERT INTO predictions_gw VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
          [(SEASON, "p1", 4, 4, queries.IF_PLAYS_VERSION, 3.0, 1, 6.7)])
    c.commit()
    c.close()
    client = TestClient(create_app(pred_db, season=SEASON))
    shown = client.get("/predictions", params={"model": queries.IF_PLAYS_VERSION}).text
    assert "chance of playing" in shown and "not a factor" not in shown
    other = client.get("/predictions", params={"model": "trees_v1"}).text
    assert "not a factor of the prediction" in other and "chance of playing" not in other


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
    assert [(f["opponent"], f["venue"], f["side"], f["attack"], f["pred"]) for f in gw4["fixtures"]] \
        == [("LIV", "H", "attack", None, 4.26)]            # a MID: attack side; no ratings here
    # Double gameweek: two matches, in kickoff order, each from p1's side.
    assert [f["venue"] for f in gw5["fixtures"]] == ["A", "H"]
    assert all(f["pred"] is None for f in gw5["fixtures"])  # no row for those fixtures
    assert gw6 == {"gameweek": 6, "fixtures": []}             # blank gameweek
    # Without predictions, fixtures still come back.
    assert queries.player_fixtures(c, SEASON, ["p1"], 4, n=1)["p1"][0]["fixtures"][0]["pred"] is None


def test_a_defender_and_a_forward_of_one_club_get_their_own_side(pred_db):
    _rate(pred_db)
    c = db.connect(pred_db)
    fx = queries.player_fixtures(c, SEASON, ["p1", "p3"], 4, n=1)       # Saka MID, Raya GKP, both ARS
    saka, raya = fx["p1"][0]["fixtures"][0], fx["p3"][0]["fixtures"][0]
    assert (saka["side"], raya["side"]) == ("attack", "defence")
    assert saka[saka["side"]] == 5 and raya[raya["side"]] == 1           # the sides differ here
    assert saka["fixture_id"] == raya["fixture_id"] and saka["attack"] == raya["attack"]
    c.close()


def test_team_page_fixture_columns(pred_db, monkeypatch):
    _rate(pred_db)
    _add_team(pred_db)
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    r = TestClient(create_app(pred_db, season=SEASON)).get("/team")
    assert ">GW4<" in r.text and ">GW5<" in r.text and ">GW8<" in r.text
    assert "Pred 3 GW" not in r.text and "fdr-5" in r.text and ">4.3<" in r.text
    assert html.unescape(r.text).count("Liverpool's attack 1, defence 5 (10 = strongest) · expected xG: ARS 2.2, LIV 0.6") >= 1
    assert "For an attacker the number is the opponent's defence" in r.text
    assert "out of date" not in r.text and "Predictions were made before GW4, so they end" not in r.text
    # A week later the predictions (made before GW4) no longer cover what's next.
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 5)
    r = TestClient(create_app(pred_db, season=SEASON)).get("/team")
    assert "out of date" not in r.text
    assert "Predictions were made before GW4, so they end at GW6." in r.text
    assert "scripts/refresh-predict.sh</code> to see GW7." in r.text


def test_easiest_teams_sums_ease_so_doubles_count(rated_dsn):
    c = db.connect(rated_dsn)
    # Attack: ARS meets LIV three times (attack 5 -> ease 6 each, a double in GW5 counts twice),
    # LIV meets ARS three times (attack 10 -> ease 1 each).
    top = queries.easiest_teams(c, SEASON, 4, n=2, k=3)
    assert [(t["short_name"], t["ease"], t["n_matches"], t["ranked"]) for t in top] == [
        ("ARS", 18, 3, True), ("LIV", 3, 3, True)]
    assert top[0]["avg_difficulty"] == pytest.approx(5.0)
    # Entries per gameweek, ready for the fixture chips: GW5 holds both matches.
    assert [len(e["fixtures"]) for e in top[0]["entries"]] == [1, 2]
    assert {f["side"] for e in top[0]["entries"] for f in e["fixtures"]} == {"attack"}
    assert queries.easiest_teams(c, SEASON, 4, n=2, k=1)[0]["short_name"] == "ARS"
    # Defence: ARS meets LIV (defence 1, ease 10 each), LIV meets ARS (defence 6, ease 5 each)
    d = queries.easiest_teams(c, SEASON, 4, n=2, k=3, side="defence")
    assert [(t["short_name"], t["ease"]) for t in d] == [("ARS", 30), ("LIV", 15)]
    assert queries.easiest_teams(c, SEASON, 4, n=2, k=3, side="bogus")[0]["ease"] == 18
    c.close()


def test_a_club_with_one_unrated_match_is_listed_last_and_never_ranked(web_dsn):
    # ratings exist at t = 4 only: GW4 matches are rated, ... make LIV unrated at GW5 by using
    # a rating set that has rows for GW4's t but whose opponent row is missing from t = 5
    _rate(web_dsn, [(SEASON, 4, 1, None, 1.5, 0.8, 1.0, 1.0, 0), (SEASON, 4, 2, None, 0.8, 1.5, 1.0, 1.0, 0),
                    (SEASON, 5, 2, None, 0.8, 1.5, 1.0, 1.0, 0)])     # at t = 5 ARS has no row
    c = db.connect(web_dsn)
    top = queries.easiest_teams(c, SEASON, 4, n=2, k=20)
    # LIV's GW5 matches are against ARS, who has no row at t = 5: unrated. ARS's are against LIV: rated.
    assert [(t["short_name"], t["ranked"], t["ease"]) for t in top] == [
        ("ARS", True, 18), ("LIV", False, None)]
    assert top[-1]["avg_difficulty"] is None
    c.close()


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


def test_best_fixtures_page(rated_dsn, monkeypatch):
    client = TestClient(create_app(rated_dsn, season=SEASON))
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    r = client.get("/best-fixtures?clubs=99&pos=XX")     # bad inputs fall back
    assert r.status_code == 200
    assert "All clubs, easiest first" in r.text and "Attack: midfielders and forwards" in r.text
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
    _rate(pred_db)
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    r = TestClient(create_app(pred_db, season=SEASON)).get("/best-fixtures?clubs=5")
    assert r.status_code == 200
    # Saka: 4.26 + 10.04 + 0.0; Salah (doubtful) 7.0 only in GW4. Header names the gameweeks.
    assert ">14.3<" in r.text and ">7.0<" in r.text and "GW4–6" in r.text
    assert "doubtful 75%" in r.text and "Ordered by z" not in r.text
    assert "Salah" in r.text and "Saka" in r.text


def test_best_fixtures_stale_predictions_skip_played_gameweeks(pred_db, monkeypatch):
    _salah_has_played(pred_db)
    _rate(pred_db)
    # Predictions were made before GW4; GW4 has been played, so only GW5-6 count.
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 5)
    r = TestClient(create_app(pred_db, season=SEASON)).get("/best-fixtures?clubs=5")
    assert r.status_code == 200
    assert ">10.0<" in r.text and ">14.3<" not in r.text and "GW5–6" in r.text
    assert "out of date" not in r.text
    assert "Predictions were made before GW4, so they end at GW6." in r.text   # covers 5, 6, not 7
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


def test_best_fixtures_without_predictions_table(rated_dsn, monkeypatch):
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    r = TestClient(create_app(rated_dsn, season=SEASON)).get("/best-fixtures?clubs=5")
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
    assert "For an attacker the number is the opponent's defence" in r.text   # the Next 3 header
    d = TestClient(create_app(web_dsn, season=SEASON)).get("/risers?pos=DEF")
    assert d.status_code == 200 and "clean-sheet" in d.text and "κ" in d.text
    assert queries.clean_sheet_kappa(_ro(web_dsn), SEASON) == 1.0     # no DEF/GKP data


def test_risers_tag_gained_set_pieces_only(web_dsn):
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
    def sp_rows(first_role_gw):
        """Saka: no role at GW3 and GW6, P1 from first_role_gw on (two fetches agree)."""
        gws = [3, 6, first_role_gw, first_role_gw + 1]
        return [{"fetched_at": f"2026-10-{n:02d}T08:00:00+00:00", "season": SEASON, "gameweek": gw,
                 "opta_code": "p1", "penalties_order": 1 if n >= 3 else None,
                 "corners_order": None, "direct_fk_order": None}
                for n, gw in enumerate(gws, start=1)]
    c = db.connect(web_dsn)
    db.upsert(c, "set_piece_orders", sp_rows(10), key=["fetched_at", "opta_code"])
    c.commit()
    c.close()
    text = TestClient(create_app(web_dsn, season=SEASON)).get("/risers").text
    # g = 11, the role began at GW10: inside the last 5 gameweeks
    assert ">gained set pieces</span>" in text and "now first-choice penalty taker" in text
    for word in ("since GW", "lost GW", "line-through"):
        assert word not in text
    # held since the first fetch: a plain badge, no tag
    c = db.connect(web_dsn)
    c.execute("DELETE FROM set_piece_orders")
    db.upsert(c, "set_piece_orders", [{**r, "penalties_order": 1} for r in sp_rows(10)],
              key=["fetched_at", "opta_code"])
    c.commit()
    c.close()
    text = TestClient(create_app(web_dsn, season=SEASON)).get("/risers").text
    assert ">gained set pieces</span>" not in text and ">P1</span>" in text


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


# --- best fixtures: the side switch, unrated clubs, no ratings ----------------

def test_best_fixtures_bottom_table_side_switch(rated_dsn, monkeypatch):
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    client = TestClient(create_app(rated_dsn, season=SEASON))
    atk, dfn = client.get("/best-fixtures").text, client.get("/best-fixtures?side=defence").text
    # the sums of 11 - difficulty are in the bottom table (attack 18, defence 30 for ARS)
    assert "<strong>18</strong>" in atk and "<strong>30</strong>" in dfn
    assert '<option value="attack"' not in atk                  # the select at the top is gone
    assert client.get("/best-fixtures?side=bogus").text == atk   # invalid: attack
    # the switch sits by the table's heading, keeps clubs, and jumps back to the table
    assert 'href="/best-fixtures?side=defence&amp;clubs=3#all-clubs"' in atk
    assert 'href="/best-fixtures?side=attack&amp;clubs=5#all-clubs" class="active"' in \
        client.get("/best-fixtures?side=attack&clubs=5").text
    assert 'class="active">Defence' in dfn
    # the filter form carries the side, so changing position or clubs doesn't reset the table
    assert '<input type="hidden" name="side" value="defence">' in dfn
    # a chosen position decides the table's side, and the switch is hidden
    gkp = client.get("/best-fixtures?pos=GKP&side=attack").text
    assert "<strong>30</strong>" in gkp and "side-switch" not in gkp
    assert '<input type="hidden" name="side" value="defence">' in gkp
    fwd = client.get("/best-fixtures?pos=FWD&side=defence").text
    assert "<strong>18</strong>" in fwd and "side-switch" not in fwd


def test_best_fixtures_unrated_club_goes_last_with_dashes(web_dsn, monkeypatch):
    # at t = 5 ARS has no row, so LIV's two GW5 matches (against ARS) are unrated
    _rate(web_dsn, [(SEASON, 4, 1, None, 1.5, 0.8, 1.0, 1.0, 0), (SEASON, 4, 2, None, 0.8, 1.5, 1.0, 1.0, 0),
                    (SEASON, 5, 2, None, 0.8, 1.5, 1.0, 1.0, 0)])
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    r = TestClient(create_app(web_dsn, season=SEASON)).get("/best-fixtures?clubs=5")
    assert r.status_code == 200
    who, table = r.text.split("All clubs, easiest first")
    assert "Arsenal</span>" in who and "Liverpool</span>" not in who          # only the ranked club gets players
    rows = table.split("<tr")[2:]                                 # after the header row
    assert "ARS" in rows[0] and "LIV" in rows[1]
    assert rows[1].count("<td class=\"num\">–</td>") == 3          # rank, ease and average


def test_pages_with_fixtures_work_without_ratings(pred_db, monkeypatch):
    """team_ratings missing, then present but empty: every page answers 200 with grey chips."""
    _add_team(pred_db)
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    pages = ["/fixtures", "/fixtures?side=defence", "/team", "/best-fixtures?clubs=5", "/stats", "/risers"]
    for state in ("missing", "empty"):
        if state == "empty":
            _rate(pred_db, [])
        client = TestClient(create_app(pred_db, season=SEASON))
        for page in pages:
            r = client.get(page)
            assert r.status_code == 200, (state, page)
            assert 'class="fdr fdr-1' not in r.text and 'class="fdr fdr-5' not in r.text, (state, page)
        assert "fdr-none" in client.get("/team").text
        assert "haven't been built yet" in client.get("/best-fixtures").text
        assert "No fixtures left" not in client.get("/best-fixtures").text


def test_no_page_writes_to_the_database(rated_dsn):
    c = db.connect(rated_dsn)
    before = c.execute("SELECT COUNT(*) FROM team_ratings").fetchone()[0]
    c.close()
    client = TestClient(create_app(rated_dsn, season=SEASON))
    for page in ("/fixtures", "/best-fixtures", "/team", "/stats", "/risers"):
        assert client.get(page).status_code == 200
    c = db.connect(rated_dsn)
    assert c.execute("SELECT COUNT(*) FROM team_ratings").fetchone()[0] == before
    c.close()


# --- round 2: numbers on chips, calmer colours, two parts, news under the name, prediction gap ----

def _lum(hex_):
    def ch(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    h = hex_[1:] if len(hex_) == 7 else "".join(c * 2 for c in hex_[1:])
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def test_middle_colours_are_nearly_grey_and_readable():
    import re
    from pathlib import Path
    css = (Path(queries.__file__).parent / "static" / "style.css").read_text()
    col = {n: re.search(rf"\.fdr-{n} \{{ background: (#\w+); color: (#\w+)", css).groups() for n in (5, 6)}
    assert col[5] == ("#e4e9e5", "#000") and col[6] == ("#ece6e6", "#000")
    for bg, fg in col.values():
        hi, lo = sorted((_lum(bg), _lum(fg)), reverse=True)
        assert (hi + 0.05) / (lo + 0.05) >= 5
    # still different from "no rating": that one keeps its dashed border
    assert re.search(r"\.fdr-none \{[^}]*dashed", css)


def test_every_chip_shows_its_number_after_the_venue(pred_db, monkeypatch):
    _rate(pred_db)
    _add_team(pred_db)
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    r = TestClient(create_app(pred_db, season=SEASON)).get("/team")
    # Saka (MID) meets LIV: attack 5; Raya (GKP) meets LIV: defence 1; the number follows the venue
    assert '<span class="fx-venue">H</span> <span class="fdr-num">5</span><span class="fx-pred">4.3</span>' in r.text
    assert '<span class="fx-venue">H</span> <span class="fdr-num">1</span>' in r.text
    # without ratings: a dash, and the grey chip
    c = db.connect(pred_db)
    c.execute("DELETE FROM team_ratings")
    c.commit()
    c.close()
    r = TestClient(create_app(pred_db, season=SEASON)).get("/team")
    assert '<span class="fx-venue">H</span> <span class="fdr-num">–</span>' in r.text and "fdr-none" in r.text


def test_the_small_chips_show_the_number_too(rated_dsn, monkeypatch):
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    r = TestClient(create_app(rated_dsn, season=SEASON)).get("/best-fixtures?clubs=5")
    import re
    minis = re.findall(r'<span class="fdr fdr-\w+ fx fx-mini".*?</span>\s*</span>', r.text, flags=re.S)
    assert minis and all('class="fdr-num"' in m for m in minis)


def _play(path, code, pts=5):
    c = db.connect(path)
    db.upsert(c, "player_gw", [
        {"season": SEASON, "gameweek": 1, "opta_code": code, "fpl_fixture_id": 1, "minutes": 90,
         "goals_scored": 0, "assists": 0, "bonus": 0, "total_points": pts, "value": 100}],
        key=["season", "gameweek", "opta_code", "fpl_fixture_id"])
    c.commit()
    c.close()


# Ratings where the two sides disagree about who has the easiest run: LIV's attack faces ARS's
# average defence (attack difficulty 5), ARS's faces a very strong LIV defence (10); but ARS's
# defence faces a weak LIV attack (1), LIV's an average ARS one (6).
_SPLIT = [(SEASON, t_, 1, None, 1.5, 1.5, 1.0, 1.0, 0) for t_ in (1, 4)] + [
          (SEASON, t_, 2, None, 0.8, 0.8, 1.0, 1.0, 0) for t_ in (1, 4)]


def _part(text, start, end):
    return text.split(start)[1].split(end)[0]


def test_best_fixtures_two_parts_rank_their_clubs_separately(pred_db, monkeypatch):
    _rate(pred_db, _SPLIT)
    _play(pred_db, "p2")      # Salah MID, LIV
    _play(pred_db, "p3")      # Raya GKP, ARS
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    r = TestClient(create_app(pred_db, season=SEASON)).get("/best-fixtures?clubs=3")
    assert r.status_code == 200
    atk = _part(r.text, "Attack: midfielders and forwards</h2>", "Defence: defenders and goalkeepers</h2>")
    dfn = _part(r.text, "Defence: defenders and goalkeepers</h2>", "All clubs, easiest first")
    # each part ranks on its own: attack LIV first (difficulty 5 each, ease 6) before ARS (10,
    # ease 1); defence ARS first (1) before LIV (6)
    first = lambda part: part.split('easy-team-name">1.')[1].split("</span>\n")[0]    # noqa: E731
    assert "Liverpool" in first(atk) and "Arsenal" in first(dfn)
    assert atk.index("Liverpool</span>") < atk.index("Arsenal</span>")
    assert dfn.index("Arsenal</span>") < dfn.index("Liverpool</span>")
    # and each lists only its positions: Salah and Saka are MID, Raya is GKP
    assert "Salah" in atk and "Saka" in atk and "Raya" not in atk
    assert "Raya" in dfn and "Salah" not in dfn and "Saka" not in dfn


def test_best_fixtures_position_filter_shows_one_part(pred_db, monkeypatch):
    _rate(pred_db, _SPLIT)
    _play(pred_db, "p2")
    _play(pred_db, "p3")
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    client = TestClient(create_app(pred_db, season=SEASON))
    both = client.get("/best-fixtures").text
    assert "Attack: midfielders" in both and "Defence: defenders" in both
    for pos, shown, hidden in (("MID", "Attack:", "Defence:"), ("FWD", "Attack:", "Defence:"),
                               ("DEF", "Defence:", "Attack:"), ("GKP", "Defence:", "Attack:")):
        t = client.get(f"/best-fixtures?pos={pos}&clubs=2").text
        assert f"{shown}" in t and f"{hidden}" not in t.split("All clubs")[0].split("<h2>", 1)[1], pos
        assert f'<option selected>{pos}</option>' in t
    assert "Raya" not in client.get("/best-fixtures?pos=MID&clubs=2").text.split("All clubs")[0]
    assert client.get("/best-fixtures?pos=XX").text == both                      # invalid: all positions


def test_best_fixtures_z_is_the_same_with_and_without_a_position(pred_db, monkeypatch):
    _rate(pred_db, _SPLIT)
    _play(pred_db, "p2")
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    from real_fpl.web import stats as web_stats
    fitted = []
    real = web_stats.analyse
    monkeypatch.setattr(web_stats, "analyse",
                        lambda rows, **kw: (fitted.append(sorted(r["opta_code"] for r in rows)), real(rows, **kw))[1])
    client = TestClient(create_app(pred_db, season=SEASON))
    client.get("/best-fixtures")
    client.get("/best-fixtures?pos=MID")
    client.get("/best-fixtures?pos=GKP")
    assert len(fitted) == 3 and fitted[0] == fitted[1] == fitted[2] and len(fitted[0]) >= 2


def test_best_fixtures_without_ratings_or_predictions_says_why(web_dsn, monkeypatch):
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    client = TestClient(create_app(web_dsn, season=SEASON))         # neither table exists
    for url in ("/best-fixtures", "/best-fixtures?pos=DEF", "/best-fixtures?side=defence"):
        r = client.get(url)
        assert r.status_code == 200 and "haven't been built yet" in r.text, url
    _rate(web_dsn, [])                                              # table there, empty
    assert "haven't been built yet" in client.get("/best-fixtures").text
    _rate_rows = _SPLIT
    c = db.connect(web_dsn)
    _many(c, "INSERT INTO team_ratings VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)", _rate_rows)
    c.commit()
    c.close()                                                       # ratings but no predictions
    r = client.get("/best-fixtures")
    assert r.status_code == 200 and "Ordered by z" in r.text and "Predictions were made" not in r.text
    assert "No predictions yet" in r.text


def test_news_goes_under_the_name_not_in_a_column(pred_db, monkeypatch):
    _rate(pred_db)
    _salah_has_played(pred_db)
    c = db.connect(pred_db)
    db.append(c, "player_snapshots", [   # append-only: a newer snapshot carries the long news
        {"snapshot_ts": "2026-09-03T08:00:00+00:00", "season": SEASON, "gameweek": 3,
         "opta_code": "p2", "now_cost": 130, "total_points": 30, "status": "d",
         "chance_of_playing_next_round": 75, "selected_by_percent": 10.0, "form": 5.0,
         "news": "Hamstring injury, a very long note that goes on and on " * 3}])
    c.commit()
    c.close()
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    r = TestClient(create_app(pred_db, season=SEASON)).get("/best-fixtures?clubs=5")
    assert "<th>Flag</th>" not in r.text
    name_cell = r.text.split("Salah</a>")[1].split("</td>")[0]
    assert 'class="player-news"' in name_cell and "doubtful 75%" in name_cell
    assert 'title="Hamstring injury' in name_cell          # the full text, in the tooltip
    import re
    from pathlib import Path
    css = (Path(queries.__file__).parent / "static" / "style.css").read_text()
    # width: 0 + min-width: 100% is what keeps a long text from widening the column
    assert re.search(r"\.player-news \{[^}]*width: 0;[^}]*min-width: 100%;[^}]*text-overflow: ellipsis", css)


def test_prediction_gap_covers_3_2_1_0_of_the_next_3():
    pred = lambda d: {"decision_gw": d, "model_version": "m"}       # noqa: E731
    gap = lambda d, up: queries.prediction_gap(pred(d), up)         # noqa: E731
    assert gap(10, 10) is None                                      # 10-12 all covered
    assert gap(9, 10)["missing_text"] == "GW12" and gap(9, 10)["ends"] == 11     # 2 of 3
    assert gap(8, 10)["missing_text"] == "GW11–12"                  # 1 of 3
    g = gap(7, 10)                                                   # 0 of 3
    assert (g["made_before"], g["ends"], g["missing_text"]) == (7, 9, "GW10–12")
    assert queries.prediction_gap(None, 10) is None                 # no predictions: another note
    assert queries.prediction_gap(pred(10), None) is None           # season over
    # near the end only the gameweeks that exist count
    assert gap(35, 37)["missing_text"] == "GW38" and gap(35, 37)["ends"] == 37
    assert gap(36, 37) is None                                      # reaches GW38: nothing missing
    assert gap(37, 38) is None and gap(34, 38)["missing_text"] == "GW38"


def test_the_gap_line_is_above_the_tables_and_replaces_out_of_date(pred_db, monkeypatch):
    _rate(pred_db)
    _add_team(pred_db)
    _salah_has_played(pred_db)
    client = TestClient(create_app(pred_db, season=SEASON))
    for up, shown in ((4, False), (5, True), (6, True)):
        monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None, up=up: up)
        for url in ("/team", "/best-fixtures"):
            if up == 6 and url == "/best-fixtures":
                continue                    # the test season has no match from GW6: nothing to rank
            t = client.get(url).text
            line = "Predictions were made before GW4, so they end at GW6."
            assert ("out of date" not in t) and ((line in t) == shown), (up, url)
            if shown:
                assert t.index(line) < t.index("<table"), url          # above the first table
                assert ("to see GW7." if up == 5 else "to see GW7–8.") in t
            assert "Predictions: <code>trees_v1</code>, made before GW4," in " ".join(t.split())   # rest stays below


def test_no_gap_line_without_predictions(rated_dsn, monkeypatch):
    _add_team(rated_dsn)
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    t = TestClient(create_app(rated_dsn, season=SEASON)).get("/team").text
    assert "No predictions yet" in t and "Predictions were made before" not in t


def test_tooltip_names_the_opponents_attack_and_defence_from_both_sides(rated_dsn):
    # ARS meets LIV: our (attack, defence) = (5, 1), so LIV's attack is 1 and its defence 5.
    # LIV meets ARS: (10, 6), so ARS's attack is 6 and its defence 10. Two different numbers
    # per match, so a swap would show.
    client = TestClient(create_app(rated_dsn, season=SEASON))
    for side in ("attack", "defence"):
        t = html.unescape(client.get(f"/fixtures?side={side}").text)
        assert "Liverpool's attack 1, defence 5 (10 = strongest) · expected xG: ARS 2.2, LIV 0.6" in t
        assert "Arsenal's attack 6, defence 10 (10 = strongest) · expected xG: LIV 0.6, ARS 2.2" in t
        assert "xG 2.2 for" not in t and "xG: ARS 2.2, LIV 0.6" in t
    t = " ".join(html.unescape(client.get("/fixtures?side=defence").text).split())
    assert "Defence shows how strong the opponent's attack is" in t
    assert "hover a chip for the opponent's attack and defence and the expected xG of both clubs" in t


def test_tooltip_venue_wording_and_missing_ratings():
    base = {"opponent_name": "Fulham", "opponent": "FUL", "club": "BHA", "kickoff_utc": "2026-12-26T15:00:00Z",
            "xg_for": 1.3, "xg_against": 1.5, "attack": 7, "defence": 6}
    from jinja2 import Environment, FileSystemLoader
    from real_fpl.web import app as app_mod
    import pathlib
    tdir = pathlib.Path(app_mod.__file__).parent / "templates"
    env = Environment(loader=FileSystemLoader(tdir), autoescape=True)
    tip = env.from_string('{% from "_macros.html" import fx_tip %}{{ fx_tip(f, gw) }}')

    def render(**kw):
        return html.unescape(tip.render(f={**base, **kw}, gw=17))
    assert render(venue="A") == ("GW17: away at Fulham, 2026-12-26 15:00 UTC · Fulham's attack 6, defence 7 "
                                 "(10 = strongest) · expected xG: BHA 1.3, FUL 1.5")
    assert render(venue="H").startswith("GW17: home to Fulham,")
    assert render(venue="A", attack=None, defence=None, xg_for=None, xg_against=None).endswith("no rating yet")
    t = render(venue="A", xg_for=None, xg_against=None)       # the opponent is rated, our own club is not
    assert t.endswith("defence 7 (10 = strongest)") and "expected xG" not in t


def test_every_chip_page_shows_the_new_tooltip_and_note(pred_db, monkeypatch):
    _rate(pred_db)
    _add_team(pred_db)
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    client = TestClient(create_app(pred_db, season=SEASON))
    for url in ("/team", "/stats", "/best-fixtures?clubs=5"):
        t = html.unescape(client.get(url).text)
        assert "xG 2.2 for" not in t, url
        assert "For an attacker the number is the opponent's defence" in t or "Attack shows how strong" in t, url
    assert "attack 1, defence 5 (10 = strongest)" in html.unescape(client.get("/best-fixtures?clubs=5").text)


# --- 007a: set-piece badges and the sp filter --------------------------------------------------

def _add_sp(path):
    """Saka P1 C2 (P1 gained GW5), Salah F1 only, Raya nothing; two fetches, GW1 and GW5."""
    c = db.connect(path)
    base = {"season": SEASON}
    rows = [
        ("2026-09-01T08:00:00+00:00", 1, "p1", None, 2, None),
        ("2026-09-01T08:00:00+00:00", 1, "p2", None, None, 1),
        ("2026-09-01T08:00:00+00:00", 1, "p3", None, None, None),
        ("2026-10-01T08:00:00+00:00", 5, "p1", 1, 2, None),
        ("2026-10-01T08:00:00+00:00", 5, "p2", None, None, 1),
        ("2026-10-01T08:00:00+00:00", 5, "p3", None, None, None),
        # FPL's list glitches now and then, so a change counts once two fetches agree
        ("2026-10-02T08:00:00+00:00", 6, "p1", 1, 2, None),
        ("2026-10-02T08:00:00+00:00", 6, "p2", None, None, 1),
        ("2026-10-02T08:00:00+00:00", 6, "p3", None, None, None),
    ]
    db.upsert(c, "set_piece_orders", [
        {**base, "fetched_at": f, "gameweek": g, "opta_code": o, "penalties_order": p,
         "corners_order": co, "direct_fk_order": fk} for f, g, o, p, co, fk in rows],
        key=["fetched_at", "opta_code"])
    c.close()


def _names(text, *names):
    return [n for n in names if n in text]


def test_players_page_badges_filter_and_sort_links(web_dsn):
    _add_sp(web_dsn)
    client = TestClient(create_app(web_dsn, season=SEASON))
    full = client.get("/players").text
    assert "P1</span>" in full and 'name="sp"' in full and "Set pieces: any player" in full
    assert "</span> <span" in full                                    # P1 and C2 are apart
    part = client.get("/players?sp=penalties", headers={"HX-Request": "true"}).text
    assert "<html" not in part and "P1</span>" in part          # partial carries badges
    assert _names(part, "Saka", "Salah", "Raya") == ["Saka"]
    assert _names(client.get("/players?sp=any").text, "Saka", "Salah", "Raya") == ["Saka", "Salah"]
    assert _names(client.get("/players?sp=free_kicks").text, "Saka", "Salah", "Raya") == ["Salah"]
    page = client.get("/players?sp=penalties").text
    assert "sp=penalties" in page and 'value="penalties" selected' in page   # kept in sort links, form
    for bad in ("bogus", ""):
        assert _names(client.get(f"/players?sp={bad}").text, "Saka", "Salah", "Raya") == [
            "Saka", "Salah", "Raya"]


def test_predictions_page_badges_filter_and_form(pred_db):
    _add_sp(pred_db)
    client = TestClient(create_app(pred_db, season=SEASON))
    page = client.get("/predictions").text
    assert "P1</span>" in page and 'name="sp"' in page
    only = client.get("/predictions?sp=penalties").text
    assert "Saka" in only and "Salah" not in only
    assert "sp=penalties" in only                                     # kept in the sort links
    assert "Salah" in client.get("/predictions?sp=bogus").text


def test_team_page_badges_and_pitch_card_shows_first_choice_only(pred_db):
    _add_team(pred_db)
    _add_sp(pred_db)
    text = TestClient(create_app(pred_db, season=SEASON)).get("/team").text
    assert "P1</span>" in text                                 # the table
    assert text.count('class="pick-sp') == 2                          # Saka (P1) and Salah (F1)
    assert ">P1<" in text and ">F1<" in text and ">C2<" not in text.split("</div>")[0]
    assert ">P1 C2<" not in text


def test_best_fixtures_badges(pred_db, monkeypatch):
    _salah_has_played(pred_db)
    _rate(pred_db)
    _add_sp(pred_db)
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    text = TestClient(create_app(pred_db, season=SEASON)).get("/best-fixtures?clubs=5").text
    assert "P1</span>" in text


def test_pages_unchanged_without_set_piece_data(pred_db, monkeypatch):
    _add_team(pred_db)
    _rate(pred_db)
    monkeypatch.setattr(queries, "upcoming_gameweek", lambda conn, season, now=None: 4)
    client = TestClient(create_app(pred_db, season=SEASON))
    c = db.connect(pred_db)
    for step in ("empty", "no table"):
        if step == "no table":
            c.execute("DROP TABLE set_piece_orders")
            c.commit()
        for url in ("/players", "/predictions", "/team", "/best-fixtures", "/players?sp=any",
                    "/predictions?sp=any"):
            r = client.get(url)
            assert r.status_code == 200 and 'name="sp"' not in r.text and "pick-sp" not in r.text
        # sp is ignored: everybody is still listed
        assert "Salah" in client.get("/players?sp=penalties").text
        assert "Salah" in client.get("/predictions?sp=penalties").text
    c.close()


# --- task 009: return dates and yellow-card marks -------------------------------

def _add_news_marks(path):
    """A newer snapshot where Saka (ARS) is out until 12 Sep, and Raya (ARS) has 4 yellow cards.
    ARS's unplayed fixtures after it: GW4 (10 Sep), GW5 (17 and 20 Sep), so Saka misses GW4."""
    c = db.connect(path)
    snap = {"season": SEASON, "gameweek": 3, "form": 5.0, "selected_by_percent": 10.0,
            "chance_of_playing_next_round": None, "snapshot_ts": "2026-09-03T08:00:00+00:00",
            "now_cost": 100, "total_points": 20}
    db.append(c, "player_snapshots", [
        {**snap, "opta_code": "p1", "status": "i", "news": "Hamstring injury - Expected back 12 Sep"},
        {**snap, "opta_code": "p2", "status": "a", "news": None},
        {**snap, "opta_code": "p3", "status": "a", "news": None},
    ])
    db.upsert(c, "player_gw", [
        {"season": SEASON, "gameweek": 1, "opta_code": "p3", "fpl_fixture_id": 1, "minutes": 90,
         "total_points": 2, "value": 55, "yellow_cards": 4, "was_home": 1, "opponent_team": 2},
    ], key=["season", "gameweek", "opta_code", "fpl_fixture_id"])
    c.close()


def test_news_marks_query(pred_db):
    from datetime import datetime, timezone
    _add_news_marks(pred_db)
    c = db.connect(pred_db)
    now = datetime(2026, 9, 5, tzinfo=timezone.utc)
    m = queries.news_marks(c, SEASON, now)
    assert m["p1"]["out"] == "out until 12 Sep · misses GW4"
    assert m["p1"]["out_short"] == "out until 12 Sep"
    assert "yc_tip" not in m["p1"] and "out" not in m["p3"]
    assert m["p3"]["yc_tip"].startswith("4 yellow cards: a 5th before his club's 19th")
    assert "p2" not in m
    # the date is past: nothing about it is shown
    assert "out" not in queries.news_marks(
        c, SEASON, datetime(2026, 9, 13, tzinfo=timezone.utc)).get("p1", {})
    c.close()


def test_news_marks_pages(pred_db, monkeypatch):
    from datetime import datetime, timezone
    import re
    _add_team(pred_db)
    _add_news_marks(pred_db)
    real = queries.news_marks
    monkeypatch.setattr(queries, "news_marks", lambda conn, season, now=None: real(
        conn, season, datetime(2026, 9, 5, tzinfo=timezone.utc)))
    client = TestClient(create_app(pred_db, season=SEASON))
    for url in ("/players", "/predictions", "/team", "/player/p1"):   # Risers needs real history
        t = client.get(url).text
        assert "out until 12 Sep" in t, url
    assert 'class="yc-card"' in client.get("/players").text
    assert ">4</span>" in client.get("/player/p3").text and "yc-card" in client.get("/player/p3").text
    team = client.get("/team").text
    cards = re.findall(r'<span class="pick-news">(.*?)</span></span>', team, re.S)
    assert cards and all("yc-card" not in x and "misses" not in x for x in cards)   # pitch cards: short
    assert "out until 12 Sep · misses GW4" in team                              # the table: full


def test_pages_render_without_snapshots_or_player_gw(pred_db):
    c = db.connect(pred_db)
    c.execute("DELETE FROM player_gw")      # no yellow cards to count
    c.commit()
    c.close()
    for season in (SEASON, "2030-31"):      # the second has no snapshot at all
        client = TestClient(create_app(pred_db, season=season))
        for url in ("/players", "/predictions", "/team", "/risers", "/player/p1", "/best-fixtures"):
            r = client.get(url)
            assert r.status_code == 200 and "yc-card" not in r.text, url


def test_marks_legend_on_about_and_links_from_the_pages(pred_db):
    _add_team(pred_db)
    _add_news_marks(pred_db)
    client = TestClient(create_app(pred_db, season=SEASON))
    about = client.get("/about").text
    assert 'id="marks"' in about and "Marks next to players" in about
    for mark in ("P1</span>", "C1</span>", "F1</span>", "gained set pieces", "out until 16 Jan",
                 'class="yc-card"', "back from injury"):
        assert mark in about, mark
    for url in ("/players", "/predictions", "/team", "/risers", "/player/p1", "/best-fixtures"):
        t = client.get(url).text
        assert 'href="/about#marks"' in t, url
        assert "1 YC from ban" not in t
# --- free hit page ---------------------------------------------------------------------------
# The solver is tested in test_freehit.py; here `freehit.solve` is replaced by a canned result of
# exactly `_solve`'s shape (a database fixture for a full 15-man squad is large and brittle).

def _fh_team(prefix, extra, in_squad=()):
    """15 players: 11 starters (1 GKP, 4 DEF, 4 MID, 2 FWD... = 11) + 4 bench, one captain."""
    shape = [("GKP", 0)] + [("DEF", 0)] * 4 + [("MID", 0)] * 4 + [("FWD", 0)] * 2 \
        + [("GKP", 1), ("DEF", 1), ("MID", 1), ("FWD", 1)]
    rows = []
    for i, (pos, bench) in enumerate(shape):
        name = extra if i == 10 else f"{prefix}{i}"
        rows.append({"opta_code": f"{prefix}c{i}", "position": pos, "name": name, "club": "ARS",
                     "cost": 55, "pts": 4.0, "owned": 12.5, "captain": i == 9, "bench": bool(bench),
                     "in_squad": i in in_squad})
    return rows


def _fh_result(diff=True):
    def team(prefix, extra, value):
        return {"value": value, "gain": value - 50.0, "objective": value,
                "solver_xi": [], "players": _fh_team(prefix, extra, in_squad=(0, 1, 2))}
    gws = []
    for k, g in enumerate((20, 21, 22)):
        main = team("m", "OnlyMain", 55.0 + k * 3)       # GW22 is the best-gain week
        gws.append({"gw": g, "current": 50.0, "chip": "free hit available",
                    "current_objective": 51.0, "main": main,
                    "diff": team("d", "OnlyDiff", 53.0 + k) if diff else None,
                    "diff_cost": 2.0 if diff else None})
    return {"model_version": "v", "decision_gw": 20, "budget": 1000, "bench": {},
            "differential": {"owned_above": 10.0, "max_starters": 3}, "window": [20, 21, 22],
            "freehit_gws": [], "gameweeks": gws, "show_gw": 22, "elapsed": 0.1}


@pytest.fixture
def fh_client(web_dsn, monkeypatch):
    from real_fpl import freehit
    monkeypatch.setattr(freehit, "solve", lambda conn, now=None: _fh_result())
    return TestClient(create_app(web_dsn, season=SEASON))


def test_free_hit_page_main_team(fh_client):
    r = fh_client.get("/team/free-hit")
    assert r.status_code == 200
    assert r.text.count("<tr") == 4                      # header + 3 gameweeks
    assert r.text.count('class="pick ') == 15 and r.text.count('class="armband"') == 1
    assert r.text.count("bench-pick") == 4
    assert "OnlyMain" in r.text and "OnlyDiff" not in r.text
    assert 'class="hl"' in r.text and "Showing GW22" in r.text    # best-gain week by default
    assert "Keeps 3 of your 15, buys 12" in r.text
    assert "At most 3 starters owned by more than 10 %" in r.text


def test_free_hit_page_diff_team_and_fallbacks(fh_client):
    r = fh_client.get("/team/free-hit?team=diff")
    assert "OnlyDiff" in r.text and "OnlyMain" not in r.text
    assert "Showing GW21" in fh_client.get("/team/free-hit?gw=21").text
    for q in ("gw=999", "gw=abc", "team=xyz"):
        r = fh_client.get("/team/free-hit?" + q)
        assert r.status_code == 200 and "Showing GW22" in r.text and "OnlyMain" in r.text


def test_free_hit_page_no_legal_team(web_dsn, monkeypatch):
    from real_fpl import freehit
    monkeypatch.setattr(freehit, "solve", lambda conn, now=None: _fh_result(diff=False))
    r = TestClient(create_app(web_dsn, season=SEASON)).get("/team/free-hit?team=diff")
    assert r.status_code == 200 and "No legal team for this gameweek" in r.text
    assert "–" in r.text


def test_free_hit_page_nodata_is_an_empty_state(web_dsn, monkeypatch):
    from real_fpl import freehit

    def boom(conn, now=None):
        raise freehit.NoData("no team yet")
    monkeypatch.setattr(freehit, "solve", boom)
    r = TestClient(create_app(web_dsn, season=SEASON)).get("/team/free-hit")
    assert r.status_code == 200 and "no team yet" in r.text


def test_free_hit_page_real_nodata_path(pred_db):
    _add_team(pred_db)       # has an unmapped pick, so the real solver raises NoData
    r = TestClient(create_app(pred_db, season=SEASON)).get("/team/free-hit")
    assert r.status_code == 200 and "No free hit options yet" in r.text


def test_team_page_links_to_free_hit_only_with_a_squad(web_dsn):
    client = TestClient(create_app(web_dsn, season=SEASON))
    assert "Free hit options" not in client.get("/team").text
    _add_team(web_dsn)
    assert "Free hit options" in client.get("/team").text
