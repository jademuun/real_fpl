"""Parser tests.

These run against a committed sample of a real API response, never the network.
A test that depends on a live API fails when someone gets injured, which teaches
you nothing and trains you to ignore red builds.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from real_fpl.transform import matches, players
from real_fpl.transform.coerce import to_bool_int, to_float, to_int
from real_fpl.transform.seasons import normalise

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def bootstrap():
    return json.loads((FIXTURES / "bootstrap_sample.json").read_text())


def test_position_map(bootstrap):
    assert players.position_map(bootstrap) == {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


def test_players_rows_use_opta_code_as_key(bootstrap):
    rows = players.players_rows(bootstrap)
    assert len(rows) == len(bootstrap["elements"])
    assert all(r["opta_code"].startswith("p") for r in rows)
    # opta_code is the 'p'-prefixed form of FPL's integer `code`; the two must
    # agree, since the whole cross-source join rests on it.
    for r in rows:
        assert r["opta_code"] == f"p{r['fpl_code']}"


def test_teams_use_pulse_id_not_opta(bootstrap):
    """Teams carry pulse_id, not opta_code -- the opposite of players."""
    rows = players.teams_rows(bootstrap, "2026-27")
    assert all(r["pl_team_id"] is not None for r in rows)
    assert all(r["opta_id"] is None for r in rows)


def test_gameweeks_rows_keep_the_deadline_text_as_served(bootstrap):
    rows = players.gameweeks_rows(bootstrap, "2026-27")
    assert len(rows) == len(bootstrap["events"])
    assert rows[0] == {"season": "2026-27", "gameweek": 1, "deadline_utc": "2026-08-21T17:30:00Z"}


def test_gameweeks_rows_skip_an_event_without_a_deadline():
    # A missing deadline must not be stored as something that reads "already passed".
    rows = players.gameweeks_rows(
        {"events": [{"id": 1, "deadline_time": "2026-08-21T17:30:00Z"},
                    {"id": 2, "deadline_time": None}, {"id": 3}]}, "2026-27")
    assert [r["gameweek"] for r in rows] == [1]


def test_snapshot_rows_carry_point_in_time_fields(bootstrap):
    rows = players.snapshot_rows(bootstrap, "2026-27", "2026-09-11T19:00:00+00:00")
    assert len(rows) == len(bootstrap["elements"])
    r = rows[0]
    assert r["snapshot_ts"] == "2026-09-11T19:00:00+00:00"
    for field in ("now_cost", "selected_by_percent", "status", "form"):
        assert field in r
    assert isinstance(r["now_cost"], int)


def test_current_gameweek(bootstrap):
    gw = players.current_gameweek(bootstrap)
    assert gw is None or isinstance(gw, int)


@pytest.mark.parametrize(
    "raw,expected",
    [("2024/25", "2024-25"), ("2024-25", "2024-25"), (" 1999/00 ", "1999-00")],
)
def test_season_normalise(raw, expected):
    assert normalise(raw) == expected


def test_season_normalise_rejects_garbage():
    with pytest.raises(ValueError):
        normalise("last year")


@pytest.mark.parametrize(
    "raw,expected", [("12.4", 12), (None, None), ("", None), ("abc", None), (7, 7)]
)
def test_to_int(raw, expected):
    assert to_int(raw) == expected


@pytest.mark.parametrize("raw,expected", [("0.35", 0.35), (None, None), ("", None)])
def test_to_float(raw, expected):
    assert to_float(raw) == expected


def test_player_gw_rows_skip_rows_without_a_key():
    """A row with no round/fixture cannot be addressed by the primary key."""
    summary = {
        "history": [
            {"round": 1, "fixture": 10, "minutes": 90, "expected_goals": "0.42"},
            {"round": None, "fixture": 11, "minutes": 45},
            {"round": 2, "fixture": None, "minutes": 20},
        ]
    }
    rows = matches.player_gw_rows(summary, "p223094", "2026-27")
    assert len(rows) == 1
    assert rows[0]["gameweek"] == 1
    assert rows[0]["expected_goals"] == 0.42
    assert rows[0]["opta_code"] == "p223094"


def test_player_season_rows_normalise_the_season_label():
    summary = {
        "history_past": [
            {"season_name": "2024/25", "total_points": 142, "start_cost": 55, "minutes": 3000}
        ]
    }
    rows = matches.player_season_rows(summary, "p154561")
    assert rows[0]["season"] == "2024-25"
    assert rows[0]["total_points"] == 142


@pytest.mark.parametrize(
    "raw,expected",
    [("True", 1), ("False", 0), ("false", 0), ("1", 1), ("0", 0), (True, 1), (False, 0),
     (None, None), ("maybe", None)],
)
def test_to_bool_int_parses_strings(raw, expected):
    # bool("False") is True in Python; truth-testing would make every away game a home game.
    assert to_bool_int(raw) == expected


def test_set_piece_rows_one_row_per_element_with_an_opta_code():
    b = json.loads((Path(__file__).parent / "fixtures" / "bootstrap_set_pieces.json").read_text())
    rows = players.set_piece_rows(b, "2026-27", "2026-09-01T08:00:00+00:00")
    assert [r["opta_code"] for r in rows] == ["p1", "p2", "p3"]       # the element without one is skipped
    assert all(r["gameweek"] == 2 and r["season"] == "2026-27" for r in rows)
    assert all(r["fetched_at"] == "2026-09-01T08:00:00+00:00" for r in rows)
    assert [(r["penalties_order"], r["corners_order"], r["direct_fk_order"]) for r in rows] == [
        (1, 2, None), (2, None, 3), (None, None, None)]           # NULL stays NULL, role-less kept


def test_set_piece_rows_gameweek_is_none_after_the_season():
    b = json.loads((Path(__file__).parent / "fixtures" / "bootstrap_set_pieces.json").read_text())
    for e in b["events"]:
        e["is_current"] = e["is_next"] = False
    assert players.set_piece_rows(b, "2026-27", "t")[0]["gameweek"] is None
