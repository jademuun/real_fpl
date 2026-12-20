"""Task 005b: the columns, the random placebo columns, the guards and the rule. No database."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "experiment_match_xg", Path(__file__).resolve().parents[1] / "scripts" / "experiment_match_xg.py")
x = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x)


def rows():
    """One match (fixture 7, season 2025-26, deadline 5): club 1 at home, club 2 away, two players
    each, and the same club-match at deadline 6 (other averages)."""
    a = dict(team_xg_for_pm=1.8, team_xg_against_pm=1.0, opp_xg_for_pm=1.2, opp_xg_against_pm=1.5)
    b = dict(team_xg_for_pm=1.2, team_xg_against_pm=1.5, opp_xg_for_pm=1.8, opp_xg_against_pm=1.0)
    out = []
    for dgw in (5, 6):
        for p, (team, opp, home, vals) in enumerate(
                [(1, 2, 1, a), (1, 2, 1, a), (2, 1, 0, b), (2, 1, 0, b)]):
            out.append(dict(season="2025-26", opta_code=f"p{p}", decision_gw=dgw, gameweek=6,
                            fpl_fixture_id=7, team=team, opponent=opp, was_home=home, **vals))
    return pd.DataFrame(out)


def ratings(mu5=1.4, home5=1.1):
    r = []
    for t, mu, home in ((5, mu5, home5), (6, 1.5, 1.2), (4, 9.0, 9.0)):
        for team in (1, 2):
            r.append(dict(season="2025-26", t=t, team=team, mu=mu, home=home))
    return pd.DataFrame(r)


def test_columns_by_hand_home_and_away():
    d = x.plain_columns(rows(), ratings())
    d5 = d[d["decision_gw"] == 5]
    home, away = d5.iloc[0], d5.iloc[2]
    # home: 1.8 x 1.5 / 1.4 x 1.1 and 1.2 x 1.0 / 1.4 / 1.1
    assert home["match_xg_for_plain"] == pytest.approx(1.8 * 1.5 / 1.4 * 1.1)
    assert home["match_xg_against_plain"] == pytest.approx(1.2 * 1.0 / 1.4 / 1.1)
    # away: 1.2 x 1.0 / 1.4 / 1.1 and 1.8 x 1.5 / 1.4 x 1.1
    assert away["match_xg_for_plain"] == pytest.approx(1.2 * 1.0 / 1.4 / 1.1)
    assert away["match_xg_against_plain"] == pytest.approx(1.8 * 1.5 / 1.4 * 1.1)
    # the two clubs mirror each other, and players of one club share the pair
    assert home["match_xg_for_plain"] == pytest.approx(away["match_xg_against_plain"])
    assert home["match_xg_against_plain"] == pytest.approx(away["match_xg_for_plain"])
    assert d5.iloc[0][list(x.PLAIN)].tolist() == d5.iloc[1][list(x.PLAIN)].tolist()
    assert d.index.equals(rows().index)


def test_columns_at_t_ignore_ratings_of_other_t():
    base = x.plain_columns(rows(), ratings())
    other = ratings()
    other.loc[other["t"] != 5, ["mu", "home"]] = [3.3, 1.9]
    changed = x.plain_columns(rows(), other)
    at5 = base["decision_gw"] == 5
    pd.testing.assert_frame_equal(base[at5], changed[at5])
    assert not np.allclose(base.loc[~at5, "match_xg_for_plain"], changed.loc[~at5, "match_xg_for_plain"])


def test_missing_rating_is_caught():
    r = ratings()
    r = r[~((r["t"] == 6) & (r["team"] == 2))]
    d = x.plain_columns(rows(), r)
    with pytest.raises(AssertionError):
        x.assert_plain_complete(d)
    x.assert_plain_complete(x.plain_columns(rows(), ratings()))


def test_random_same_seed_same_values_whatever_the_order():
    d = rows()
    a = x.random_columns(d, 3)
    shuffled = d.sample(frac=1, random_state=1)
    b = x.random_columns(shuffled, 3).loc[d.index]
    pd.testing.assert_frame_equal(a, b)
    # one deadline's rows only: the draw belongs to the club-match, not to what else is loaded
    c = x.random_columns(d.iloc[:3], 3)
    pd.testing.assert_frame_equal(a.iloc[:3], c)


def test_random_players_share_pair_and_clubs_mirror():
    a = x.random_columns(rows(), 0)
    a5 = a[a["decision_gw"] == 5]
    assert a5.iloc[0][list(x.RANDOM)].tolist() == a5.iloc[1][list(x.RANDOM)].tolist()
    home, away = a5.iloc[0], a5.iloc[2]
    assert home["rand_for"] == away["rand_against"] and home["rand_against"] == away["rand_for"]
    assert home["rand_for"] != home["rand_against"]
    # the same club-match at another deadline: same draw
    a6 = a[a["decision_gw"] == 6]
    assert a6.iloc[0]["rand_for"] == home["rand_for"]


def test_random_different_seeds_differ_and_look_like_xg():
    d = pd.DataFrame({"season": "2025-26", "fpl_fixture_id": range(4000), "team": 1, "opponent": 2})
    a, b = x.random_columns(d, 0), x.random_columns(d, 1)
    assert not np.allclose(a["rand_for"], b["rand_for"])
    assert a["rand_for"].mean() == pytest.approx(1.4, abs=0.03)
    assert a["rand_for"].std() == pytest.approx(1.4 / np.sqrt(8), abs=0.03)


@pytest.mark.parametrize("player,match,beats,loses,expected", [
    ((-0.04, -0.01), (-0.05, -0.002), 95, 5, "pass"),
    ((-0.04, -0.01), (-0.05, -0.002), 100, 0, "pass"),
    ((-0.04, -0.01), (-0.05, -0.002), 94, 6, "can't tell"),          # good intervals, only 94 beaten
    ((-0.04, 0.01), (-0.05, -0.002), 100, 0, "can't tell"),          # one interval touches 0
    ((-0.04, -0.01), (-0.05, 0.0), 100, 0, "can't tell"),            # 0 itself is not below 0
    ((0.01, 0.04), (0.002, 0.05), 5, 95, "drop"),
    ((0.01, 0.04), (0.002, 0.05), 0, 100, "drop"),
    ((0.01, 0.04), (0.002, 0.05), 6, 94, "can't tell"),              # bad intervals, worse than only 94
    ((-0.01, 0.04), (0.002, 0.05), 0, 100, "can't tell"),
    ((0.0, 0.04), (0.002, 0.05), 0, 100, "can't tell"),
    ((-0.02, 0.02), (-0.03, 0.03), 50, 50, "can't tell"),
])
def test_verdict_each_line_of_the_rule(player, match, beats, loses, expected):
    assert x.verdict(player, match, beats, loses) == expected


def test_random_summary_counts_ties_as_neither():
    s = x.random_summary(3.0, 4.0, np.array([3.0] * 3 + [2.0] * 2 + [5.0] * 95))
    assert (s["c_beats"], s["c_loses_to"]) == (95, 2)
    assert s["lowest"] == pytest.approx(-2.0) and s["highest"] == pytest.approx(1.0)


def test_run2_base_check_stops_before_anything_else_is_fitted():
    fitted = []

    def fit(name):
        fitted.append(name)
        return name

    with pytest.raises(x.BaseCheckFailed):
        x.fit_base_first(fit, lambda _p: x.check_base_run2(25_766, 4.60), ["C", "rand"])
    assert fitted == ["base"]
    fitted.clear()
    x.fit_base_first(fit, lambda _p: x.check_base_run2(25_766, 4.5694), ["C", "rand"])
    assert fitted == ["base", "C", "rand"]


def test_base_check_limits():
    x.check_base_run2(25_766, 4.5695 + 0.0009)
    for n, mse in ((25_765, 4.5695), (25_766, 4.5695 + 0.0011), (25_766, 4.5695 - 0.0011)):
        with pytest.raises(x.BaseCheckFailed):
            x.check_base_run2(n, mse)
    x.check_base_run1(3.84794)
    with pytest.raises(x.BaseCheckFailed):
        x.check_base_run1(3.8480)


def frame(season, last_gw=20):
    n = last_gw
    return pd.DataFrame({"season": season, "decision_gw": range(1, n + 1), "gameweek": range(1, n + 1)})


def test_check_rows_accepts_the_right_split():
    tr = pd.concat([frame("2024-25"), frame("2025-26")])
    x.check_rows(tr, frame("2026-27", 15), "2026-27")
    x.check_rows(frame("2024-25"), frame("2025-26", 38), "2025-26")


@pytest.mark.parametrize("bad_train,season", [
    ("2025-26", "2025-26"),            # the scored season in the fit
    ("2023-24", "2025-26"),            # never
    ("2022-23", "2025-26"),
])
def test_check_rows_refuses_wrong_seasons(bad_train, season):
    with pytest.raises(AssertionError):
        x.check_rows(pd.concat([frame("2024-25"), frame(bad_train)]), frame(season), season)
    with pytest.raises(AssertionError):
        x.check_rows(frame(bad_train), frame(season), season)


def test_check_rows_refuses_2026_27_above_gw15():
    tr = pd.concat([frame("2024-25"), frame("2025-26")])
    with pytest.raises(AssertionError):
        x.check_rows(tr, frame("2026-27", 16), "2026-27")
    late = frame("2026-27", 15)
    late.loc[0, "gameweek"] = 16
    with pytest.raises(AssertionError):
        x.check_rows(tr, late, "2026-27")
    # 2026-27 can never be in a fit for the other season
    with pytest.raises(AssertionError):
        x.check_rows(pd.concat([frame("2024-25"), frame("2026-27", 16)]), frame("2025-26"), "2025-26")
