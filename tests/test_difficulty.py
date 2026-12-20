"""Our own fixture difficulty (task 005a): pure formulas, no database.

Each test is worked by hand from the formulas in transform/difficulty.py.
"""

from __future__ import annotations

import pytest

from real_fpl.transform import difficulty as D


def test_attack_and_defence_edges():
    # xG an average club would create / concede: 0.99, 1.0, 1.99, 2.0
    assert [D.attack_difficulty(x) for x in (0.99, 1.0, 1.99, 2.0)] == [10, 9, 2, 1]
    assert [D.defence_difficulty(x) for x in (0.99, 1.0, 1.99, 2.0)] == [1, 2, 9, 10]
    # clamped far outside the range, and every step in between is 0.125 wide
    assert D.attack_difficulty(5.0) == 1 and D.attack_difficulty(0.0) == 10
    assert D.defence_difficulty(5.0) == 10 and D.defence_difficulty(0.0) == 1
    assert D.attack_difficulty(1.124) == 9 and D.attack_difficulty(1.125) == 8


def test_fixture_hand_worked_with_venue_and_forecast():
    # opponent 7: att 0.8, def 1.2, league mu 1.4, H = 1.25. Our club 3: att 1.1, def 0.9.
    rows = [{"t": 5, "team": 7, "att": 0.8, "def": 1.2, "mu": 1.4, "home": 1.25},
            {"t": 5, "team": 3, "att": 1.1, "def": 0.9, "mu": 1.4, "home": 1.25}]
    r = D.Ratings(rows)
    # we are at home: xg_for_avg = 1.4 x 1.2 x 1.25 = 2.1; xg_against_avg = 1.4 x 0.8 / 1.25 = 0.896
    f = r.fixture(6, 3, 7, True)
    assert f["attack"] == 1 and f["defence"] == 1   # 2.1 >= 2.0 -> attack 1; 0.896 < 1.0 -> defence 1
    assert f["xg_for"] == pytest.approx(2.1 * 1.1) and f["xg_against"] == pytest.approx(0.896 * 0.9)
    # away: xg_for_avg = 1.4 x 1.2 / 1.25 = 1.344 -> attack 9 - floor(2.752) = 7
    #       xg_against_avg = 1.4 x 0.8 x 1.25 = 1.4 -> defence 2 + floor(3.2) = 5
    f = r.fixture(6, 3, 7, False)
    assert (f["attack"], f["defence"]) == (7, 5)


def test_the_same_fixture_gives_every_club_the_same_difficulty():
    rows = [{"t": 2, "team": k, "att": 0.7 + 0.1 * k, "def": 1.5 - 0.1 * k, "mu": 1.3, "home": 1.2}
            for k in (1, 2, 3)]
    r = D.Ratings(rows)
    a, b = r.fixture(3, 1, 3, True), r.fixture(3, 2, 3, True)
    assert (a["attack"], a["defence"]) == (b["attack"], b["defence"])
    assert a["xg_for"] != b["xg_for"]                  # only the forecast differs


def test_choice_of_t():
    ts = [1, 2, 5, 9]
    assert D.choose_t(ts, 5) == 5                       # a past match: its own gameweek's t
    assert D.choose_t(ts, 7) == 5                       # between deadlines: the newest before it
    assert D.choose_t(ts, 30) == 9                      # a future match: the newest
    assert D.choose_t(ts, 30, cap=6) == 5               # the advice never uses a t after D
    assert D.choose_t(ts, 1) == 1                       # GW1 uses t = 1
    assert D.choose_t([2, 5], 1) is None                # nothing at or before it: no rating


def test_no_rating_is_none_never_a_fallback():
    r = D.Ratings([{"t": 2, "team": 1, "att": 1.0, "def": 1.0, "mu": 1.3, "home": 1.2}])
    assert r.fixture(1, 1, 2, True) == D.NO_RATING       # no t <= 1
    assert r.fixture(3, 1, 2, True) == D.NO_RATING       # the opponent has no row
    own_missing = r.fixture(3, 9, 1, True)                # only the club's own row is missing
    assert own_missing["attack"] is not None and own_missing["xg_for"] is None
    assert not D.Ratings() and D.Ratings().fixture(3, 1, 2, True) == D.NO_RATING


def test_side_for_position():
    assert [D.side_for(p) for p in ("FWD", "MID", "DEF", "GKP")] == ["attack", "attack", "defence", "defence"]
