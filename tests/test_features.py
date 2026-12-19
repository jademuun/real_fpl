"""Target table rules, on a tiny hand-built season where every awkward case occurs.

Teams 1-4. Gameweeks:
    GW1  1-2, 3-4                    finished
    GW2  1-3, 2-4                    finished
    GW3  2-3                         finished   (team 1 has a BLANK)
    GW4  1-4, then 2-1               finished   (team 1 has a DOUBLE)
    GW5  1-3, 2-4                    not played
    GW6  1-2                         not played
So the last fully finished gameweek is 4 and deadlines run GW2..GW5.

Players (plus p_t4 on team 4, who only keeps fixture 12 supplied with stats):
    p_reg   team 1 throughout (GW1, GW2, both GW4 matches)
    p_new   joins team 1 in GW4
    p_move  team 2 in GW1-2, then team 3 from GW3
    p_left  team 1 in GW1 only, then gone
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from real_fpl import db
from real_fpl.features.target import TABLE, build_target

S = "2099-00"

FIXTURES = [
    # id, gw, kickoff, home, away, finished
    (11, 1, "2099-08-01T15:00Z", 1, 2, 1),
    (12, 1, "2099-08-01T15:00Z", 3, 4, 1),
    (21, 2, "2099-08-08T15:00Z", 1, 3, 1),
    (22, 2, "2099-08-08T15:00Z", 2, 4, 1),
    (31, 3, "2099-08-15T15:00Z", 2, 3, 1),
    (41, 4, "2099-08-22T15:00Z", 1, 4, 1),
    (42, 4, "2099-08-25T19:00Z", 2, 1, 1),
    (51, 5, "2099-08-29T15:00Z", 1, 3, 0),
    (52, 5, "2099-08-29T15:00Z", 2, 4, 0),
    (61, 6, "2099-09-05T15:00Z", 1, 2, 0),
]

PLAYER_GW = [
    # opta, fixture, gw, was_home, points, minutes
    ("p_reg", 11, 1, 1, 2, 90),
    ("p_reg", 21, 2, 1, 6, 90),
    ("p_reg", 41, 4, 1, 9, 90),
    ("p_reg", 42, 4, 0, 1, 30),
    ("p_new", 41, 4, 1, 0, 0),
    ("p_new", 42, 4, 0, 2, 60),
    ("p_move", 11, 1, 0, 1, 90),
    ("p_move", 22, 2, 1, 3, 90),
    ("p_move", 31, 3, 0, 5, 90),   # now away side = team 3
    ("p_left", 11, 1, 1, 0, 0),
    # A team-4 player: fixture 12 would otherwise have no player stats at all, and a
    # finished match without stats is (rightly) not "settled". He also gives GW5's
    # unplayed match 52 a row to predict.
    ("p_t4", 12, 1, 0, 1, 90),
    ("p_t4", 22, 2, 0, 2, 90),
    ("p_t4", 41, 4, 0, 1, 90),
]


@pytest.fixture
def conn(dsn):
    c = db.connect(dsn)
    db.init_db(c)
    db.upsert(c, "fixtures", [
        {"season": S, "fpl_fixture_id": i, "gameweek": gw, "kickoff_utc": ko,
         "team_h": h, "team_a": a, "finished": fin}
        for i, gw, ko, h, a, fin in FIXTURES
    ], key=("season", "fpl_fixture_id"))
    db.upsert(c, "player_gw", [
        {"season": S, "gameweek": gw, "opta_code": o, "fpl_fixture_id": fx,
         "was_home": home, "total_points": pts, "minutes": mins}
        for o, fx, gw, home, pts, mins in PLAYER_GW
    ], key=("season", "gameweek", "opta_code", "fpl_fixture_id"))
    build_target(c)
    return c


def rows(conn, opta, t):
    return [tuple(r) for r in conn.execute(
        f"SELECT gameweek, horizon, fpl_fixture_id, team, points FROM {TABLE} "
        "WHERE opta_code=%s AND decision_gw=%s ORDER BY kickoff_utc", (opta, t))]


def test_blank_gameweek_does_not_stretch_the_window(conn):
    """Before GW2: team 1 plays GW2, nothing in GW3, twice in GW4 -- and NOT GW5,
    which "the next 3 matches" would have reached."""
    assert rows(conn, "p_reg", 2) == [
        (2, 0, 21, 1, 6),
        (4, 2, 41, 1, 9),
        (4, 2, 42, 1, 1),
    ]


def test_double_gameweek_is_two_rows_in_one_gameweek(conn):
    r = rows(conn, "p_reg", 3)
    gw4 = [x for x in r if x[0] == 4]
    assert len(gw4) == 2 and {x[1] for x in gw4} == {1}
    assert sum(x[4] for x in gw4) == 10  # the gameweek total is a sum of its rows


def test_unplayed_matches_have_null_points(conn):
    assert rows(conn, "p_reg", 5) == [(5, 0, 51, 1, None), (6, 1, 61, 1, None)]


def test_deadlines_stop_after_the_live_one(conn):
    assert {r[0] for r in conn.execute(f"SELECT DISTINCT decision_gw FROM {TABLE}")} == {2, 3, 4, 5}


def test_eligibility_uses_only_the_past(conn):
    """p_new is listed from GW4. At deadlines 2-4 nobody had seen him at the club,
    so he gets no rows -- even though, with hindsight, he played in GW4."""
    for t in (2, 3, 4):
        assert rows(conn, "p_new", t) == []
    assert [r[2] for r in rows(conn, "p_new", 5)] == [51, 61]


def test_transfer_is_followed_from_the_next_deadline(conn):
    assert {r[3] for r in rows(conn, "p_move", 3)} == {2}  # last seen at team 2 (GW2)
    assert {r[3] for r in rows(conn, "p_move", 4)} == {3}  # last seen at team 3 (GW3)


def test_player_who_left_scores_zero_then_drops_out(conn):
    """Eligible before GW2 (he was at the club); he never played again, so the
    finished GW2 match is 0 -- what owning him paid. From GW3 he is gone."""
    assert rows(conn, "p_left", 2)[0] == (2, 0, 21, 1, 0)
    assert rows(conn, "p_left", 3) == []


# ---------------------------------------------------------------------------
# The live gameweek comes from deadlines; "played" means settled
# ---------------------------------------------------------------------------

# One deadline 90 minutes before each gameweek's first kickoff, like FPL's.
DEADLINES = {2: "2099-08-08T13:30:00Z", 3: "2099-08-15T13:30:00Z", 4: "2099-08-22T13:30:00Z",
             5: "2099-08-29T13:30:00Z", 6: "2099-09-05T13:30:00Z"}


def at(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def store_deadlines(conn, deadlines=DEADLINES):
    db.upsert(conn, "gameweeks",
              [{"season": S, "gameweek": gw, "deadline_utc": d} for gw, d in deadlines.items()],
              key=("season", "gameweek"))


def decision_gws(conn):
    return {r[0] for r in conn.execute(f"SELECT DISTINCT decision_gw FROM {TABLE}")}


def play(conn, fixture, gw, players):
    """Mark a fixture finished and give players (opta, was_home, points, minutes) rows in it."""
    conn.execute("UPDATE fixtures SET finished=1 WHERE season=%s AND fpl_fixture_id=%s",
                 (S, fixture))
    db.upsert(conn, "player_gw", [
        {"season": S, "gameweek": gw, "opta_code": o, "fpl_fixture_id": fixture,
         "was_home": h, "total_points": pts, "minutes": mins} for o, h, pts, mins in players
    ], key=("season", "gameweek", "opta_code", "fpl_fixture_id"))


def test_live_gameweek_is_the_first_deadline_still_ahead(conn):
    """GW5's deadline has passed and only one of its two matches is played. The stored rule
    ("last finished gameweek + 1") would still say GW5; the live gameweek is 6."""
    store_deadlines(conn)
    play(conn, 51, 5, [("p_reg", 1, 4, 90), ("p_move", 0, 2, 90)])
    build_target(conn, now=at("2099-08-30T12:00:00Z"))
    assert decision_gws(conn) == {2, 3, 4, 5, 6}
    # Match 52 isn't played: its row is one to predict, not a 0.
    assert rows(conn, "p_t4", 5) == [(5, 0, 52, 4, None)]
    assert rows(conn, "p_reg", 5)[0] == (5, 0, 51, 1, 4)


def test_before_a_deadline_it_is_still_the_live_gameweek(conn):
    store_deadlines(conn)
    build_target(conn, now=at("2099-08-28T12:00:00Z"))   # GW5's deadline is 29 Aug
    assert decision_gws(conn) == {2, 3, 4, 5}


def test_no_deadlines_stored_keeps_the_old_rule(conn):
    """A closed season, or a database pulled before the server stored deadlines."""
    build_target(conn, now=at("2100-01-01T00:00:00Z"))   # the clock must not matter
    assert decision_gws(conn) == {2, 3, 4, 5}


def test_all_deadlines_past_means_the_last_gameweek(conn):
    store_deadlines(conn)
    build_target(conn, now=at("2100-01-01T00:00:00Z"))
    assert decision_gws(conn) == {2, 3, 4, 5, 6}


def test_deadlines_of_one_season_leave_another_on_the_old_rule(conn):
    store_deadlines(conn, {2: "2099-08-08T13:30:00Z"})   # only GW2's deadline known...
    build_target(conn, now=at("2099-08-01T00:00:00Z"))
    assert decision_gws(conn) == {2}                      # ...so the live gameweek is 2
    db.upsert(conn, "gameweeks", [{"season": "1999-00", "gameweek": 2, "deadline_utc": "x"}],
              key=("season", "gameweek"))
    build_target(conn, now=at("2099-08-01T00:00:00Z"))
    assert decision_gws(conn) == {2}                      # another season's rows change nothing


def test_finished_but_without_stats_is_not_played(conn):
    """Fixture 51 is finished (a fresh fixtures fetch) but player_gw still holds only the
    pre-match 0-minute rows. It must not become "0 points, 0 minutes" as the truth, and it
    must not be anybody's as-of match."""
    store_deadlines(conn)
    play(conn, 51, 5, [("p_reg", 1, 0, 0), ("p_move", 0, 0, 0)])
    build_target(conn, now=at("2099-08-30T12:00:00Z"))
    assert rows(conn, "p_reg", 5)[0] == (5, 0, 51, 1, None)
    asof = {r[0] for r in conn.execute(f"SELECT DISTINCT asof_fixture_id FROM {TABLE}")}
    assert 51 not in asof
    # Team 1's most recent match before GW6 is still 42, not the unsettled 51.
    assert conn.execute(f"SELECT DISTINCT asof_fixture_id FROM {TABLE} "
                        "WHERE opta_code='p_reg' AND decision_gw=6").fetchall()[0][0] == 42
    # Once the stats arrive, the same fixture settles.
    play(conn, 51, 5, [("p_reg", 1, 4, 90), ("p_move", 0, 2, 90)])
    build_target(conn, now=at("2099-08-30T12:00:00Z"))
    assert rows(conn, "p_reg", 5)[0] == (5, 0, 51, 1, 4)


def test_rebuild_is_idempotent(conn):
    n = conn.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
    assert build_target(conn) == n


# ---------------------------------------------------------------------------
# model_rows: features as of the deadline
# ---------------------------------------------------------------------------

from real_fpl.features.model_rows import (  # noqa: E402
    DC_INPUTS, FEATURES, FEATURES_EX_DC, FEATURES_LAST, FEATURES_MATCH_XG, FEATURES_MATCH_XG_PLAIN,
    FEATURES_RATINGS, build_all)

SCORES = {11: (1, 0), 12: (2, 2), 21: (0, 1), 22: (3, 0), 31: (1, 1), 41: (2, 0), 42: (1, 1)}
POSITIONS = {"p_reg": "DEF", "p_new": "MID", "p_move": "FWD", "p_left": "GKP", "p_t4": "MID"}


@pytest.fixture
def built(conn):
    for fx, (h, a) in SCORES.items():
        conn.execute("UPDATE fixtures SET team_h_score=%s, team_a_score=%s "
                     "WHERE season=%s AND fpl_fixture_id=%s", (h, a, S, fx))
    # Simple, hand-checkable stats derived from each row's points and minutes.
    conn.execute("""UPDATE player_gw SET
        expected_goals = total_points / 10.0, expected_assists = 0.0,
        expected_goal_involvements = total_points / 10.0,
        starts = (minutes >= 60)::int, bonus = 0, bps = 10, value = 50,
        defensive_contribution = 11""")
    db.upsert(conn, "season_players",
              [{"season": S, "opta_code": o, "position": p} for o, p in POSITIONS.items()],
              key=("season", "opta_code"))
    conn.commit()
    build_all(conn)
    return conn


def feature(conn, opta, t, fixture, col):
    return conn.execute(f"SELECT {col} FROM model_rows WHERE opta_code=%s AND decision_gw=%s "
                        "AND fpl_fixture_id=%s", (opta, t, fixture)).fetchone()[0]


def test_player_features_use_matches_before_the_deadline(built):
    # Before GW3: GW1 (2 pts) and GW2 (6 pts) only.
    assert feature(built, "p_reg", 3, 41, "points_pm") == pytest.approx(4.0)
    assert feature(built, "p_reg", 3, 41, "n_listed") == 2
    # Before GW5: both GW4 matches too (2+6+9+1)/4.
    assert feature(built, "p_reg", 5, 51, "points_pm") == pytest.approx(4.5)


def test_features_are_frozen_across_horizons(built):
    """The GW4 rows decided before GW2 use the same player numbers as the GW2 row."""
    for col in ("points_pm", "minutes_pm", "xgi90", "price"):
        vals = {feature(built, "p_reg", 2, fx, col) for fx in (21, 41, 42)}
        assert len(vals) == 1, col


def test_opponent_is_measured_as_of_the_same_deadline(built):
    """Before GW4, team 1's two GW4 opponents: team 4 has played 2 matches (it
    blanked GW3), team 2 has played 3. Each opponent is measured up to its own
    most recent match. (Before GW3 both had played 2: a GW3 match is not before
    the GW3 deadline -- the first draft of this test got that wrong.)"""
    assert feature(built, "p_reg", 4, 41, "opp_n") == 2   # vs team 4
    assert feature(built, "p_reg", 4, 42, "opp_n") == 3   # vs team 2


@pytest.mark.parametrize("opta, dc, expected", [
    ("p_reg", 9, 0.0), ("p_reg", 10, 1.0),      # DEF: 10
    ("p_t4", 11, 0.0), ("p_t4", 12, 1.0),       # MID: 12
    ("p_move", 11, 0.0), ("p_move", 12, 1.0),   # FWD: 12, like MID
    ("p_gk", 30, None),                         # GKP: can't earn DC points at all
    ("p_reg", None, None), ("p_move", None, None),  # stat not measured (2024-25)
])
def test_dc_hit_rate_uses_the_positions_threshold(built, opta, dc, expected):
    # A keeper WITH minutes: p_left never plays, so his NULL would prove nothing.
    db.upsert(built, "player_gw", [
        {"season": S, "gameweek": 1, "opta_code": "p_gk", "fpl_fixture_id": 11, "was_home": 1,
         "minutes": 90, "total_points": 2, "starts": 1, "value": 50}],
        key=("season", "gameweek", "opta_code", "fpl_fixture_id"))
    db.upsert(built, "season_players", [{"season": S, "opta_code": "p_gk", "position": "GKP"}],
              key=("season", "opta_code"))
    built.execute("UPDATE player_gw SET defensive_contribution = %s", (dc,))
    built.commit()
    build_all(built)
    # Before GW2 every one of them has played exactly one match (GW1).
    rates = {r[0] for r in built.execute(
        "SELECT dc_hit_rate FROM model_rows WHERE opta_code=%s AND decision_gw=2", (opta,))}
    assert rates == {expected}


def test_points_split_into_dc_and_the_rest(built):
    # p_reg (DEF) hits in GW1 and GW4's 41 only; p_t4 (MID) has 11: one short.
    built.execute("UPDATE player_gw SET defensive_contribution = "
                  "CASE WHEN opta_code='p_reg' AND fpl_fixture_id IN (11, 41) THEN 10 "
                  "WHEN opta_code='p_reg' THEN 9 ELSE 11 END")
    built.commit()
    build_all(built)
    assert feature(built, "p_reg", 4, 41, "dc_points") == 2
    assert feature(built, "p_reg", 4, 41, "points_ex_dc") == 7          # 9 - 2
    assert feature(built, "p_reg", 4, 42, "dc_points") == 0
    assert feature(built, "p_t4", 4, 41, "dc_points") == 0
    # Inputs before GW3: GW1 (2 pts, 2 of them DC) and GW2 (6 pts).
    assert feature(built, "p_reg", 3, 41, "points_ex_dc_pm") == pytest.approx(3.0)
    assert feature(built, "p_reg", 3, 41, "points_ex_dc_l4") == pytest.approx(3.0)
    assert feature(built, "p_reg", 3, 41, "points_pm") == pytest.approx(4.0)  # v1's is untouched
    assert (feature(built, "p_reg", 3, 41, "dc_hits"), feature(built, "p_reg", 3, 41, "dc_chances")) == (1, 2)
    bad = built.execute("SELECT COUNT(*) FROM model_rows WHERE (points IS NULL) <> (dc_points IS NULL) "
                        "OR (points IS NULL) <> (points_ex_dc IS NULL) "
                        "OR points <> points_ex_dc + dc_points").fetchone()[0]
    assert bad == 0
    assert built.execute("SELECT COUNT(*) FROM model_rows WHERE points IS NULL").fetchone()[0] > 0


def test_dc_prior_is_the_positions_share_before_the_deadline(built):
    # MIDs: p_t4 plays GW1, GW2, GW4; give him a hit in GW2 only.
    built.execute("UPDATE player_gw SET defensive_contribution = "
                  "CASE WHEN opta_code='p_t4' AND gameweek=2 THEN 12 ELSE 0 END")
    built.commit()
    build_all(built)
    prior = dict(tuple(r) for r in built.execute(
        "SELECT DISTINCT decision_gw, dc_prior FROM model_rows WHERE position='MID'"))
    assert prior[2] == 0.0                       # GW1 only
    assert prior[3] == pytest.approx(0.5)        # GW1 and GW2
    # GW4 adds p_t4's miss and p_new's 60 minutes; his 0-minute row is no appearance.
    assert prior[5] == pytest.approx(1 / 4)
    assert built.execute("SELECT COUNT(dc_prior) FROM model_rows WHERE position='GKP'").fetchone()[0] == 0


def test_without_dc_data_nothing_changes(built):
    # A season like 2024-25: the stat wasn't measured.
    built.execute("UPDATE player_gw SET defensive_contribution = NULL")
    built.commit()
    build_all(built)
    assert built.execute("SELECT COUNT(*) FROM model_rows WHERE dc_points <> 0 OR points_ex_dc <> points "
                         "OR points_ex_dc_pm <> points_pm OR points_ex_dc_l4 <> points_l4 "
                         "OR dc_prior IS NOT NULL OR dc_chances <> 0").fetchone()[0] == 0


def test_an_unsettled_match_stays_out_of_every_running_total(built):
    """Design point 4's question: can a later deadline's features include the 0-minute rows
    of an unsettled match? Yes, if it sits BEFORE a settled match in kickoff order. Here
    fixture 41 (GW4, 22 Aug) loses its stats while 42 (GW4, 25 Aug) keeps them. Team 1's
    as-of match before GW5 is 42, and the running totals up to it run through 41's row.
    That row must not count as a match he was listed for (n_listed), nor 41 as a match
    his club played (team_n)."""
    built.execute("UPDATE player_gw SET total_points=0, minutes=0 WHERE fpl_fixture_id=41")
    built.commit()
    build_all(built)
    # p_reg's history: GW1 (2 pts), GW2 (6), GW4's 42 (1) -- not 41's phantom 0.
    assert feature(built, "p_reg", 5, 51, "n_listed") == 3
    assert feature(built, "p_reg", 5, 51, "points_pm") == pytest.approx(3.0)
    assert feature(built, "p_reg", 5, 51, "team_n") == 3        # 11, 21, 42
    assert feature(built, "p_reg", 5, 51, "minutes_pm") == pytest.approx((90 + 90 + 30) / 3)


def _set_match(conn, opta, fixture, minutes, starts):
    conn.execute("UPDATE player_gw SET minutes=%s, starts=%s WHERE opta_code=%s AND fpl_fixture_id=%s",
                 (minutes, starts, opta, fixture))


def test_minutes_last_is_the_as_of_matchs_minutes(built):
    # p_reg: GW1 90, GW2 90, then GW4's 41 (90) and 42 (30).
    assert feature(built, "p_reg", 2, 21, "minutes_last") == 90     # first match
    assert feature(built, "p_reg", 3, 41, "minutes_last") == 90
    assert feature(built, "p_reg", 5, 51, "minutes_last") == 30     # a double gameweek: the later one
    assert feature(built, "p_new", 5, 51, "minutes_last") == 60     # after 0 minutes in 41
    # horizons 0-2 share the value of their deadline
    assert len({feature(built, "p_reg", 2, fx, "minutes_last") for fx in (21, 41, 42)}) == 1


def test_minutes_last_ignores_an_unsettled_match(built):
    # 41 loses everyone's stats (unsettled, see the test above), 42 stays: 42's minutes.
    built.execute("UPDATE player_gw SET total_points=0, minutes=0 WHERE fpl_fixture_id=41")
    _set_match(built, "p_reg", 42, 77, 1)
    built.commit()
    build_all(built)
    assert feature(built, "p_reg", 5, 51, "minutes_last") == 77


NEW_005 = FEATURES_RATINGS + FEATURES_MATCH_XG + FEATURES_MATCH_XG_PLAIN


def _features_before(conn, last_t):
    # Both models' inputs, the 003b columns, what the DC formula reads, and task 005's columns.
    cols = ", ".join(dict.fromkeys(FEATURES + FEATURES_EX_DC + FEATURES_LAST + DC_INPUTS + NEW_005))
    return conn.execute(
        f"SELECT season, opta_code, decision_gw, fpl_fixture_id, {cols} FROM model_rows "
        "WHERE decision_gw <= %s ORDER BY 1, 2, 3, 4", (last_t,)).fetchall()


@pytest.mark.parametrize("t", [2, 3, 4, 5])
def test_no_feature_sees_the_future(built, t):
    """THE leakage test. Rewrite everything that happened from gameweek t on --
    points, minutes, starts, xG, price, scores -- and rebuild. Every feature on a row
    decided at or before t must be unchanged; only targets may move."""
    before = [tuple(r) for r in _features_before(built, t)]
    targets_before = built.execute("SELECT SUM(points) FROM model_rows").fetchone()[0]

    # minutes = 45 and flipped starts, NOT 90 and 1: most sample matches already are 90 minutes
    # and a start, so rewriting them to that would not move minutes_last, and a
    # leak in them would pass.
    built.execute("""UPDATE player_gw SET total_points = total_points + 7, minutes = 45,
                     starts = 1 - starts, expected_goals = expected_goals + 0.9,
                     expected_goal_involvements = expected_goal_involvements + 0.9,
                     value = value + 9, bonus = 3, bps = 40, defensive_contribution = 0
                     WHERE gameweek >= %s""", (t,))
    built.execute("UPDATE fixtures SET team_h_score = team_h_score + 3 WHERE gameweek >= %s", (t,))
    built.commit()
    build_all(built)

    after = [tuple(r) for r in _features_before(built, t)]
    assert after == before
    # NULL = NULL would pass trivially: every 005 column must have values on these rows
    # (the first four columns of a row are the key; the rest follow `cols`)
    cols = list(dict.fromkeys(FEATURES + FEATURES_EX_DC + FEATURES_LAST + DC_INPUTS + NEW_005))
    for c in NEW_005:
        i = 4 + cols.index(c)
        assert any(r[i] is not None for r in before), f"{c} is NULL on every row up to t={t}"
    if t <= 4:  # there were finished matches from t on, so the change must reach the targets
        assert built.execute("SELECT SUM(points) FROM model_rows").fetchone()[0] != targets_before


def test_the_005_columns_stay_out_of_every_model_tuple():
    new = set(NEW_005)
    assert not new & (set(FEATURES) | set(FEATURES_EX_DC) | set(FEATURES_LAST))
    assert len(new) == 8


# A 4-club season worked out by hand. K is made huge so every rating is exactly 1 (the prior wins),
# which leaves B = mu x H^(+-1), and C (plain averages) different for each club. One player per
# club, so a club's xG is his expected_goals.
HAND_XG = {  # fixture: (home club, home xG, away club, away xG)
    1: (1, 2.0, 2, 0.5), 2: (3, 1.0, 4, 1.5), 3: (2, 1.0, 3, 0.5), 4: (4, 0.5, 1, 1.5)}
HAND_GW = {1: 1, 2: 1, 3: 2, 4: 2}


@pytest.fixture
def hand(conn, monkeypatch):
    from real_fpl.transform import ratings
    monkeypatch.setattr(ratings, "K", 1e12)
    cn = conn
    cn.execute("DELETE FROM player_gw")
    cn.execute("DELETE FROM fixtures")
    db.upsert(cn, "fixtures", [
        {"season": S, "fpl_fixture_id": i, "gameweek": HAND_GW.get(i, 3), "kickoff_utc": f"2099-09-0{i}T15:00Z",
         "team_h": h, "team_a": a, "finished": int(i <= 4)}
        for i, h, a in [(1, 1, 2), (2, 3, 4), (3, 2, 3), (4, 4, 1), (5, 1, 3), (6, 2, 4)]
    ], key=("season", "fpl_fixture_id"))
    rows = []
    for fx, (h, xh, a, xa) in HAND_XG.items():
        for club, xg, was_home in ((h, xh, 1), (a, xa, 0)):
            rows.append({"season": S, "gameweek": HAND_GW[fx], "opta_code": f"c{club}", "fpl_fixture_id": fx,
                         "was_home": was_home, "total_points": 0, "minutes": 90, "expected_goals": xg})
    db.upsert(cn, "player_gw", rows, key=("season", "gameweek", "opta_code", "fpl_fixture_id"))
    cn.commit()
    build_all(cn)
    return cn


def test_match_xg_columns_by_hand_on_a_four_club_season(hand):
    # Deadline GW3: all four matches are before it. Home sides' xG 2.0, 1.0, 1.0, 0.5 (mean 1.125),
    # away sides' 0.5, 1.5, 0.5, 1.5 (mean 1.0): mu = 8.5 / 8, H = sqrt(1.125 / 1.0).
    mu, H = 8.5 / 8, (1.125 / 1.0) ** 0.5
    cols = ", ".join(NEW_005)

    def row(opta, fixture):
        return dict(zip(NEW_005, hand.execute(
            f"SELECT {cols} FROM model_rows WHERE opta_code=%s AND decision_gw=3 AND fpl_fixture_id=%s",
            (opta, fixture)).fetchone()))
    # Club 1 at home to club 3 (fixture 5). Plain averages as of GW3:
    #   club 1: xG for (2.0 + 1.5) / 2 = 1.75, against (0.5 + 0.5) / 2 = 0.5
    #   club 3: xG for (1.0 + 0.5) / 2 = 0.75, against (1.5 + 1.0) / 2 = 1.25
    r = row("c1", 5)
    assert r["team_att"] == pytest.approx(1.0) and r["opp_def"] == pytest.approx(1.0)
    assert r["match_xg_for"] == pytest.approx(mu * H)
    assert r["match_xg_against"] == pytest.approx(mu / H)
    assert r["match_xg_for_plain"] == pytest.approx(mu * (1.75 / mu) * (1.25 / mu) * H)
    assert r["match_xg_against_plain"] == pytest.approx(mu * (0.75 / mu) * (0.5 / mu) / H)
    # The same match from the away side (club 3's player): mirror image.
    r3 = row("c3", 5)
    assert r3["match_xg_for"] == pytest.approx(mu / H)
    assert r3["match_xg_against"] == pytest.approx(mu * H)
    assert r3["match_xg_for_plain"] == pytest.approx(r["match_xg_against_plain"])
    assert r3["match_xg_against_plain"] == pytest.approx(r["match_xg_for_plain"])
    # B and C really differ here, so the test can tell a mix-up of them apart
    assert abs(r["match_xg_for"] - r["match_xg_for_plain"]) > 0.3
    # the table keeps the league level and one row per club
    tr = hand.execute("SELECT mu, home, n_matches FROM team_ratings WHERE season=%s AND t=3 "
                      "AND team=1", (S,)).fetchone()
    assert tuple(tr) == (pytest.approx(mu), pytest.approx(H), 2)
    assert hand.execute("SELECT COUNT(*) FROM team_ratings WHERE t=3").fetchone()[0] == 4
