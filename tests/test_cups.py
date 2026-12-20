"""European and cup matches (task 014). No network: the fetcher is faked and the samples in
tests/fixtures/pl_official/ are real responses, trimmed (their line-ups have no `birth`, so
tests that need one add it by hand)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from real_fpl import cli, db
from real_fpl.sources import fpl as fpl_source
from real_fpl.sources import pl_official
from real_fpl.transform import cups as t

SAMPLES = Path(__file__).parent / "fixtures" / "pl_official"
S = "2026-27"


def sample(name: str) -> dict:
    return json.loads((SAMPLES / f"{name}.json").read_text())


# Pulse ids of the clubs in the samples (= teams.pl_team_id).
MILAN, SUNDERLAND, LIVERPOOL, NEWCASTLE, PSG, ARSENAL = 64, 29, 10, 23, 67, 1
PALACE, CITY, WOLVES, EVERTON = 6, 11, 38, 7
OUR_CLUBS = {SUNDERLAND, LIVERPOOL, NEWCASTLE, ARSENAL, PALACE, CITY, WOLVES, EVERTON}


def sides(match: dict) -> dict[int, int]:
    """{pl team id: sum of minutes} over every player of the match (our clubs or not)."""
    ids = {to for to in (s["team"]["id"] for s in match["teams"])}
    rows, _ = t.match_rows(match, set(ids))
    out: dict[int, int] = {}
    for r in rows:
        out[r["pl_team_id"]] = out.get(r["pl_team_id"], 0) + r["minutes"]
    return out


# --- minutes ----------------------------------------------------------------

def test_both_sides_of_every_sample_sum_to_full_time():
    assert sides(sample("match_one_pl_club")) == {MILAN: 990, SUNDERLAND: 990}
    assert sides(sample("match_two_pl_clubs")) == {LIVERPOOL: 990, NEWCASTLE: 990}
    assert sides(sample("match_extra_time")) == {PSG: 1320, ARSENAL: 1320}


def synth(events, extra_time=False) -> dict:
    """A tiny match: team 1 has starters 1-11 and subs 12-14, team 2 has 21-31 and 32-34."""
    def team(tid, first):
        mk = lambda i: {"id": float(i), "altIds": {"opta": f"p{i}"}}
        return {"teamId": tid, "lineup": [mk(first + i) for i in range(11)],
                "substitutes": [mk(first + 11 + i) for i in range(3)]}
    return {"id": 1.0, "status": "C", "extraTime": extra_time,
            "teams": [{"team": {"id": 1.0, "name": "A"}}, {"team": {"id": 2.0, "name": "B"}}],
            "teamLists": [team(1, 1), team(2, 21)], "events": events}


def ev(person, kind, desc, secs, phase):
    return {"personId": float(person), "type": kind, "description": desc,
            "clock": {"secs": float(secs)}, "phase": phase}


def mins(match):
    rows, _ = t.match_rows(match, {1, 2})
    return {r["opta_code"]: (r["started"], r["came_on"], r["minutes"]) for r in rows}


def test_a_substitute_who_is_himself_taken_off():
    m = mins(synth([ev(3, "S", "OFF", 3600, "2"), ev(12, "S", "ON", 3600, "2"),
                    ev(12, "S", "OFF", 4500, "2"), ev(13, "S", "ON", 4500, "2")]))
    assert m["p3"] == (1, 0, 60)
    assert m["p12"] == (0, 1, 15)      # on at 60, off at 75
    assert m["p13"] == (0, 1, 15)      # on at 75 for the rest
    assert m["p14"] == (0, 0, 0)       # unused substitute: a row, 0/0/0


def test_a_sub_on_at_90_plus_has_came_on_but_zero_minutes():
    # 95' on the clock, still phase 2: capped to 90, so his 0 minutes keep the sum exact.
    m = mins(synth([ev(4, "S", "OFF", 5700, "2"), ev(12, "S", "ON", 5700, "2")]))
    assert m["p12"] == (0, 1, 0)
    assert m["p4"] == (1, 0, 90)


def test_a_first_half_stoppage_time_sub_is_capped_at_45():
    # 50' on the clock in phase 1 (45+5): counts as 45, so 45 + 45 = 90 for the two of them.
    m = mins(synth([ev(6, "S", "OFF", 3000, "1"), ev(12, "S", "ON", 3000, "1")]))
    assert m["p6"][2] == 45 and m["p12"] == (0, 1, 45)


def test_extra_time_runs_to_120_and_a_sub_at_90_plus_in_phase_2_plays_the_extra_30():
    m = mins(synth([ev(4, "S", "OFF", 5700, "2"), ev(12, "S", "ON", 5700, "2")], extra_time=True))
    assert m["p12"] == (0, 1, 30) and m["p4"][2] == 90 and m["p5"][2] == 120


@pytest.mark.parametrize("code, warns", [("R", False), ("YR", False), ("??", True)])
def test_a_sending_off_ends_the_minutes(caplog, code, warns):
    m = mins(synth([ev(5, "B", code, 3600, "2"), ev(7, "B", "Y", 3000, "1")]))
    assert m["p5"] == (1, 0, 60)
    assert m["p7"][2] == 90            # a first yellow changes nothing
    assert ("sending-off" in caplog.text) == warns   # only an unknown code is worth a look


def test_a_second_yellow_is_a_sending_off():
    m = mins(synth([ev(5, "B", "Y", 1200, "1"), ev(5, "B", "Y", 4200, "2")]))
    assert m["p5"] == (1, 0, 70)


def test_a_second_yellow_also_reported_as_a_red_counts_once():
    m = mins(synth([ev(5, "B", "Y", 1200, "1"), ev(5, "B", "Y", 4200, "2"), ev(5, "B", "R", 4260, "2")]))
    assert m["p5"] == (1, 0, 70)


def test_a_card_for_someone_not_on_the_pitch_changes_nothing():
    assert mins(synth([ev(13, "B", "R", 3600, "2")]))["p13"] == (0, 0, 0)


# --- one match: who is stored -----------------------------------------------

def test_only_premier_league_clubs_are_stored_and_ids_are_ints():
    rows, _ = t.match_rows(sample("match_one_pl_club"), {SUNDERLAND})
    assert {r["pl_team_id"] for r in rows} == {SUNDERLAND}
    assert len(rows) == 11 + 12                          # starters plus the whole bench
    assert all(isinstance(r["pl_team_id"], int) and isinstance(r["pl_fixture_id"], int)
               for r in rows)
    rows2, _ = t.match_rows(sample("match_two_pl_clubs"), {LIVERPOOL, NEWCASTLE})
    assert {r["pl_team_id"] for r in rows2} == {LIVERPOOL, NEWCASTLE}


def _drop_starters(match, team_id, n):
    team = next(x for x in match["teamLists"] if x["teamId"] == team_id)
    del team["lineup"][:n]


def test_one_missing_starter_is_stored_with_a_warning(caplog):
    """The API really forgets one now and then; losing the whole match would be worse."""
    m = sample("match_two_pl_clubs")
    _drop_starters(m, LIVERPOOL, 1)
    rows, _ = t.match_rows(m, {LIVERPOOL, NEWCASTLE})
    started = {c: sum(r["started"] for r in rows if r["pl_team_id"] == c) for c in (LIVERPOOL, NEWCASTLE)}
    assert started == {LIVERPOOL: 10, NEWCASTLE: 11}
    assert "only 10 starters" in caplog.text


def test_an_implausible_line_up_is_refused():
    m = sample("match_one_pl_club")
    _drop_starters(m, SUNDERLAND, 2)                 # 9 left: more than a forgotten player
    with pytest.raises(t.BadLineup):
        t.match_rows(m, {SUNDERLAND})
    m["teamLists"] = []
    with pytest.raises(t.BadLineup):
        t.match_rows(m, {SUNDERLAND})


def test_birth_dates_come_from_millis_in_utc_including_before_1970():
    assert t.birth_date({"date": {"millis": 946944000000.0}}) == "2000-01-04"
    assert t.birth_date({"date": {"millis": -86400000.0}}) == "1969-12-31"
    assert t.birth_date({}) is None and t.birth_date(None) is None


# --- storage ----------------------------------------------------------------

class FakeFetcher:
    """Stands in for pl_fetcher(): serves canned JSON and records every request."""

    def __init__(self, lists=None, matches=None, broken=(), players=()):
        self.lists, self.matches, self.broken, self.players = lists or {}, matches or {}, set(broken), players
        self.requests: list[tuple[str, str]] = []

    def get_json(self, url, params=None, *, label, archive=True):
        self.requests.append((label, url))
        if label == "cup-fixtures":
            return self.lists.get(params["comps"], list_of([entry(900000 + params["comps"], 800, 801, "U")]))
        if label == "cup-match":
            fid = int(url.rsplit("/", 1)[1])
            if fid in self.broken:
                raise RuntimeError("504")
            return self.matches[fid]
        if label == "cup-players":
            return self.players[params["page"]] if params["page"] < len(self.players) else {"content": []}
        raise AssertionError(label)

    def count(self, label):
        return sum(1 for lab, _ in self.requests if lab == label)


def entry(fid, home, away, status, millis=1796932800000.0, extra=False):
    return {"id": float(fid), "status": status, "kickoff": {"millis": millis}, "extraTime": extra,
            "teams": [{"team": {"id": float(home), "name": f"club {home}"}},
                      {"team": {"id": float(away), "name": f"club {away}"}}]}


def list_of(entries, n=None):
    return {"pageInfo": {"numEntries": len(entries) if n is None else n}, "content": entries}


@pytest.fixture
def conn(dsn):
    c = db.connect(dsn)
    db.init_db(c)
    db.upsert(c, "teams", [{"season": S, "fpl_team_id": i, "pl_team_id": pid, "name": f"club {pid}"}
                           for i, pid in enumerate(sorted(OUR_CLUBS), start=1)],
              key=("season", "fpl_team_id"))
    return c


@pytest.fixture
def world(conn):
    """A fetcher with the real samples: Sunderland's finished Milan match in the UEFA lists,
    the cup list samples for EFL and FA Cup, and the other two sample matches."""
    ucl = list_of([entry(132215, MILAN, SUNDERLAND, "C"), entry(124478, LIVERPOOL, NEWCASTLE, "C"),
                   entry(128702, PSG, ARSENAL, "C", extra=True)])
    return FakeFetcher(
        lists={2: ucl, 5: sample("fixtures_efl_cup"), 4: sample("fixtures_fa_cup")},
        matches={132215: sample("match_one_pl_club"), 124478: sample("match_two_pl_clubs"),
                 128702: sample("match_extra_time")})


def run(conn, fetcher, **kw):
    return pl_official.ingest_cups(conn, fetcher=fetcher, **kw)


def count(conn, table):
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_stores_matches_and_lineups_of_our_clubs_only(conn, world):
    r = run(conn, world)
    assert r["problems"] == [] and r["matches"] == 3
    ids = {x[0] for x in conn.execute("SELECT pl_fixture_id FROM cup_fixtures")}
    # Ipswich v Leicester, Plymouth v Coventry, Bristol R v Cambridge: no club of ours.
    assert 131353 not in ids and 131361 not in ids and 132456 not in ids
    assert {132215, 124478, 128702, 132494, 132491, 132670, 132645, 132668} == ids
    teams = {x[0] for x in conn.execute("SELECT DISTINCT pl_team_id FROM cup_player_match")}
    assert teams == {SUNDERLAND, LIVERPOOL, NEWCASTLE, ARSENAL}      # not Milan, not PSG
    assert conn.execute("SELECT COUNT(*) FROM cup_player_match WHERE minutes = 0 AND started = 0 "
                        "AND came_on = 0").fetchone()[0] > 0           # unused substitutes
    f = conn.execute("SELECT kickoff_utc, extra_time, home_name FROM cup_fixtures "
                     "WHERE pl_fixture_id = 128702").fetchone()
    assert f[0].endswith("Z") and f[1] == 1


def test_stored_sides_sum_to_full_time(conn, world):
    run(conn, world)
    got = {(r[0], r[1]): r[2] for r in conn.execute(
        "SELECT pl_fixture_id, pl_team_id, SUM(minutes) FROM cup_player_match GROUP BY 1, 2")}
    assert got == {(132215, SUNDERLAND): 990, (124478, LIVERPOOL): 990, (124478, NEWCASTLE): 990,
                   (128702, ARSENAL): 1320}


def test_a_rerun_stores_nothing_twice_and_asks_for_no_stored_match_again(conn, world):
    run(conn, world)
    first = (count(conn, "cup_fixtures"), count(conn, "cup_player_match"))
    assert world.count("cup-match") == 3 and world.count("cup-fixtures") == 5
    run(conn, world)
    assert (count(conn, "cup_fixtures"), count(conn, "cup_player_match")) == first
    assert world.count("cup-match") == 3                     # no new match requests
    assert world.count("cup-fixtures") == 10                 # the lists are asked again


@pytest.mark.parametrize("bad", [list_of([]), list_of([entry(1, SUNDERLAND, 5, "U")], n=3)],
                         ids=["empty", "short"])
def test_an_empty_or_short_list_stores_and_deletes_nothing(conn, world, bad):
    run(conn, world)
    before = count(conn, "cup_fixtures")
    world.lists[5] = bad                                     # EFL Cup now broken
    r = run(conn, world)
    assert any("EFL" in p for p in r["problems"])
    assert count(conn, "cup_fixtures") == before             # the upcoming Palace match stays
    assert conn.execute("SELECT 1 FROM cup_fixtures WHERE pl_fixture_id = 132491").fetchone()


def test_a_vanished_upcoming_match_is_deleted_but_a_finished_one_never(conn, world):
    run(conn, world)
    world.lists[5] = list_of([entry(132494, CITY, 32, "L")])        # Palace's match is gone
    world.lists[2] = list_of([entry(555, 90, 91, "U")])             # the finished ones are gone too
    run(conn, world)
    ids = {x[0] for x in conn.execute("SELECT pl_fixture_id FROM cup_fixtures")}
    assert 132491 not in ids                                  # upcoming, vanished: deleted
    assert {132215, 124478, 128702} <= ids                    # finished: kept, with their line-ups
    assert count(conn, "cup_player_match") > 0


def test_a_list_without_any_of_our_clubs_deletes_nothing(conn, world):
    run(conn, world)
    world.lists[5] = list_of([entry(777, 90, 91, "U")])
    run(conn, world)
    assert conn.execute("SELECT 1 FROM cup_fixtures WHERE pl_fixture_id = 132491").fetchone()


def test_a_finished_match_stays_finished_whatever_a_later_list_says(conn, world):
    """Turned back into "U", it would be deleted, line-ups included, once a list omits it."""
    run(conn, world)
    lineups = count(conn, "cup_player_match")
    world.lists[2] = list_of([entry(132215, MILAN, SUNDERLAND, "U"), entry(124478, LIVERPOOL, NEWCASTLE, "C")])
    run(conn, world)
    world.lists[2] = list_of([entry(124478, LIVERPOOL, NEWCASTLE, "C")])
    run(conn, world)
    assert conn.execute("SELECT status FROM cup_fixtures WHERE pl_fixture_id = 132215").fetchone()[0] == "C"
    assert count(conn, "cup_player_match") == lineups


def test_a_missing_lineup_is_skipped_then_retried_and_others_still_stored(conn, world):
    broken = sample("match_one_pl_club")
    broken["teamLists"] = []
    world.matches[132215] = broken
    r = run(conn, world)
    assert r["matches"] == 2 and r["skipped"] == 1
    assert not conn.execute("SELECT 1 FROM cup_player_match WHERE pl_fixture_id = 132215").fetchone()
    world.matches[132215] = sample("match_one_pl_club")             # the API has it by next run
    r = run(conn, world)
    assert r["matches"] == 1 and r["skipped"] == 0
    assert conn.execute("SELECT 1 FROM cup_player_match WHERE pl_fixture_id = 132215").fetchone()


def test_one_failing_match_does_not_stop_the_rest(conn, world):
    world.broken = {132215}
    r = run(conn, world)
    assert r["matches"] == 2 and r["skipped"] == 1
    conn.execute("SELECT 1")                                  # connection still usable


def test_a_database_error_for_one_match_does_not_stop_the_rest(conn, world, monkeypatch):
    real = pl_official.fill_birth_dates
    def poisoned(c, births):
        if not hasattr(poisoned, "done"):
            poisoned.done = True
            c.execute("SELECT * FROM no_such_table")
        return real(c, births)
    monkeypatch.setattr(pl_official, "fill_birth_dates", poisoned)
    r = run(conn, world)
    assert r["matches"] == 2 and r["skipped"] == 1


def test_no_teams_means_no_requests(dsn):
    c = db.connect(dsn)
    db.init_db(c)
    f = FakeFetcher()
    r = pl_official.ingest_cups(c, fetcher=f)
    assert f.requests == [] and r["problems"]


# --- birth dates ------------------------------------------------------------

def test_birth_dates_fill_null_only_and_never_add_a_player(conn):
    db.upsert(conn, "players", [
        {"opta_code": "pa", "web_name": "empty", "birth_date": None},
        {"opta_code": "pb", "web_name": "fpl", "birth_date": "1999-01-01"},
    ], key=("opta_code",))
    n = pl_official.fill_birth_dates(conn, {"pa": "2000-01-04", "pb": "2001-02-02", "pnew": "2002-03-03"})
    assert n == 1
    got = dict(tuple(r) for r in conn.execute("SELECT opta_code, birth_date FROM players"))
    assert got == {"pa": "2000-01-04", "pb": "1999-01-01"}


def test_lineup_birth_dates_are_used_and_a_player_missing_from_players_is_still_stored(conn, world):
    m = sample("match_one_pl_club")
    sunderland = next(tl for tl in m["teamLists"] if tl["teamId"] == SUNDERLAND)
    a, b = sunderland["lineup"][0], sunderland["lineup"][1]
    a["birth"] = {"date": {"millis": 946944000000.0}}
    b["birth"] = {"date": {"millis": 946944000000.0}}
    world.matches[132215] = m
    opta_a, opta_b = a["altIds"]["opta"], b["altIds"]["opta"]
    db.upsert(conn, "players", [{"opta_code": opta_a, "web_name": "a"}], key=("opta_code",))
    run(conn, world)
    assert conn.execute("SELECT birth_date FROM players WHERE opta_code = %s", (opta_a,)).fetchone()[0] == "2000-01-04"
    assert not conn.execute("SELECT 1 FROM players WHERE opta_code = %s", (opta_b,)).fetchone()
    assert conn.execute("SELECT 1 FROM cup_player_match WHERE opta_code = %s", (opta_b,)).fetchone()


def test_the_player_list_fills_birth_dates_only_with_a_season_backfill(conn, world):
    page = sample("players")
    world.players = [page]
    db.upsert(conn, "players", [{"opta_code": "p232980", "web_name": "Aarons"}], key=("opta_code",))
    run(conn, world)                                          # the daily run: no player list
    assert world.count("cup-players") == 0
    run(conn, world, player_list=True)
    assert world.count("cup-players") == 2                    # the page, then the empty one
    assert conn.execute("SELECT birth_date FROM players WHERE opta_code = 'p232980'").fetchone()[0] == "2000-01-04"


def test_an_empty_player_list_is_reported(conn, world):
    r = run(conn, world, player_list=True)                    # world.players is empty
    assert any("player list" in p for p in r["problems"])


# --- fetch-fpl --all --------------------------------------------------------

def _all_run(dsn, monkeypatch, cups_step, fixtures_ok=True):
    from typer.testing import CliRunner

    c = db.connect(dsn)
    db.init_db(c)
    monkeypatch.setattr(cli.db, "connect", lambda *a, **k: c)
    monkeypatch.delenv("REAL_FPL_ENTRY_ID", raising=False)
    bootstrap = json.loads((Path(__file__).parent / "fixtures" / "bootstrap_sample.json").read_text())

    def fixtures(conn):
        if not fixtures_ok:
            raise RuntimeError("down")
        return 1

    monkeypatch.setattr(fpl_source, "fetch_bootstrap", lambda conn: (bootstrap, None))
    monkeypatch.setattr(fpl_source, "ingest_fixtures", fixtures)
    monkeypatch.setattr(fpl_source, "ingest_player_histories", lambda conn, b, progress=None: {
        "players_fetched": 0, "player_gw_rows": 0, "player_season_rows": 0, "failures": []})
    monkeypatch.setattr(pl_official, "ingest_cups", cups_step)
    result = CliRunner().invoke(cli.app, ["fetch-fpl", "--all"])
    return result, c


@pytest.mark.parametrize("failure", ["network", "database"])
def test_a_cups_failure_inside_all_leaves_the_fpl_data_and_exits_0(dsn, monkeypatch, failure):
    def broken(conn, *a, **k):
        if failure == "database":
            conn.execute("SELECT * FROM no_such_table")
        raise RuntimeError("pulselive is down")

    result, c = _all_run(dsn, monkeypatch, broken)
    assert result.exit_code == 0, result.output
    assert "cup matches fetch failed" in result.output
    assert count(c, "player_snapshots") > 0 and count(c, "teams") > 0
    c.execute("SELECT 1")


def test_all_runs_cups_last_for_the_current_season_only(dsn, monkeypatch):
    calls = []
    def step(conn, seasons=None, **k):
        calls.append((seasons, k))
        return {"fixtures": 0, "matches": 0, "skipped": 0, "births": 0, "problems": []}
    result, _ = _all_run(dsn, monkeypatch, step)
    assert result.exit_code == 0 and calls == [(None, {"player_list": False})]


def test_all_still_runs_cups_when_the_fpl_fixtures_failed(dsn, monkeypatch):
    """A different API: FPL being down says nothing about this one."""
    ran = []
    def step(conn, seasons=None, **k):
        ran.append("cups")
        return {"fixtures": 0, "matches": 0, "skipped": 0, "births": 0, "problems": []}
    result, _ = _all_run(dsn, monkeypatch, step, fixtures_ok=False)
    assert result.exit_code == 0 and ran == ["cups"]


def test_a_player_without_an_opta_code_is_reported_not_silently_dropped(caplog):
    match = json.loads((Path(__file__).parent / "fixtures" / "pl_official" / "match_one_pl_club.json").read_text())
    ours = next(x for x in match["teamLists"] if int(x["teamId"]) == 29)   # Sunderland
    ours["lineup"][0]["altIds"] = {}
    n = len(ours["lineup"]) + len(ours["substitutes"])
    rows, _ = t.match_rows(match, {29})
    assert len(rows) == n - 1 and "no opta code" in caplog.text
