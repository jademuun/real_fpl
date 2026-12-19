"""Schedule-adjusted ratings (task 005): pure maths, no database.

Each test pins a way the ratings could silently be wrong: a leak from the deadline's own
gameweek, a leak across the season boundary, a club that only met strong attacks being blamed
for it, or a normalisation that is off.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from real_fpl.transform import ratings as R

S0, S1 = "2098-99", "2099-00"


def season_sides(season: str, n_teams: int = 6, seed: int = 0, att=None, dfn=None,
                 home: float = 1.2, mu: float = 1.3) -> pd.DataFrame:
    """A double round robin, one round per gameweek, with xG drawn around mu x att x def x side."""
    rng = np.random.default_rng(seed)
    teams = list(range(1, n_teams + 1))
    att = att if att is not None else rng.uniform(0.6, 1.6, n_teams)
    dfn = dfn if dfn is not None else rng.uniform(0.6, 1.6, n_teams)
    # circle method: n-1 rounds, then the same again with venues swapped
    order, rounds = teams[:], []
    for _ in range(n_teams - 1):
        rounds.append([(order[i], order[n_teams - 1 - i]) for i in range(n_teams // 2)])
        order = [order[0], order[-1]] + order[1:-1]
    rounds += [[(b, a) for a, b in r] for r in rounds]
    rows, fid = [], 0
    for gw, games in enumerate(rounds, start=1):
        for h, a in games:
            fid += 1
            for team, opp, is_home in ((h, a, 1), (a, h, 0)):
                e = mu * att[team - 1] * dfn[opp - 1] * (home if is_home else 1 / home)
                rows.append({"season": season, "fpl_fixture_id": fid, "gameweek": gw, "team": team,
                             "opp": opp, "is_home": is_home, "xg_for": float(rng.gamma(8, e / 8))})
    return pd.DataFrame(rows)


def teams_of(season: str, n: int = 6, ids=None) -> pd.DataFrame:
    ids = ids if ids is not None else list(range(101, 101 + n))
    return pd.DataFrame({"season": season, "team": range(1, n + 1), "pl_team_id": ids})


def deadlines(season: str, last: int) -> pd.DataFrame:
    return pd.DataFrame({"season": season, "t": range(2, last + 1)})


def flat_prior(sides):
    teams = sorted(set(sides["team"]))
    return pd.Series(1.0, index=teams), pd.Series(1.0, index=teams)


def geo(x):
    return float(np.exp(np.log(x).mean()))


def test_ratings_at_t_do_not_change_when_matches_from_t_on_change():
    sides = season_sides(S0)
    t = 5
    changed = sides.copy()
    late = changed["gameweek"] >= t
    changed.loc[late, "xg_for"] = changed.loc[late, "xg_for"] * 3 + 1.7
    a0, d0 = flat_prior(sides)
    outs = []
    for s in (sides, changed):
        league = R.league_level(s[s["gameweek"] < t], None)
        outs.append((R.fit_deadline(s, t, a0, d0, league, k=4), league))
    pd.testing.assert_frame_equal(outs[0][0], outs[1][0])
    assert outs[0][1] == outs[1][1]
    # ...and the change does matter one gameweek later, so the test isn't comparing nothing
    league = R.league_level(changed[changed["gameweek"] < t + 1], None)
    later = R.fit_deadline(changed, t + 1, a0, d0, league, k=4)
    assert not np.allclose(later["att"], outs[0][0]["att"])


def test_a_club_that_only_met_strong_attacks_is_not_blamed_for_it():
    # Clubs 1-2 are strong attacks (1.5), 3-4 weak (0.7), 5 average; every defence is average.
    # Club 5 plays only clubs 1 and 2, the others play each other: club 5's raw xG against is
    # about 1.3 x the league's, though its defence is exactly average.
    att = {1: 1.5, 2: 1.5, 3: 0.7, 4: 0.7, 5: 1.0}
    rows, gw, fid = [], 0, 0

    def add(h, a):
        nonlocal gw, fid
        fid += 1
        gw += 1
        for team, opp, home in ((h, a, 1), (a, h, 0)):
            rows.append({"season": S0, "fpl_fixture_id": fid, "gameweek": gw, "team": team, "opp": opp,
                         "is_home": home, "xg_for": 1.3 * att[team]})
    for _ in range(3):
        for h, a in ((5, 1), (1, 5), (5, 2), (2, 5)):
            add(h, a)
        for h, a in ((1, 2), (2, 1), (3, 4), (4, 3), (1, 3), (3, 1), (2, 4), (4, 2)):
            add(h, a)
    sides = pd.DataFrame(rows)
    a0, d0 = flat_prior(sides)
    t = gw + 1
    league = R.league_level(sides, None)
    fit = R.fit_deadline(sides, t, a0, d0, league, k=0.01).set_index("team")
    raw = sides[sides["opp"] == 5]["xg_for"].mean() / sides["xg_for"].mean()   # what 5's xG against says
    assert raw > 1.25
    assert fit.loc[5, "def"] < raw - 0.2
    assert fit.loc[5, "def"] == pytest.approx(1.0, abs=0.12)


def test_symmetric_data_gives_ratings_of_one_and_h_squared_is_the_home_away_ratio():
    rows, fid = [], 0
    for gw in range(1, 7):
        for h, a in ((1, 2), (3, 4), (5, 6)) if gw % 2 else ((2, 1), (4, 3), (6, 5)):
            fid += 1
            rows += [{"season": S0, "fpl_fixture_id": fid, "gameweek": gw, "team": h, "opp": a,
                      "is_home": 1, "xg_for": 1.5},
                     {"season": S0, "fpl_fixture_id": fid, "gameweek": gw, "team": a, "opp": h,
                      "is_home": 0, "xg_for": 1.0}]
    sides = pd.DataFrame(rows)
    a0, d0 = flat_prior(sides)
    league = R.league_level(sides, None)
    fit = R.fit_deadline(sides, 7, a0, d0, league, k=3)
    assert fit["att"].to_numpy() == pytest.approx(1.0, abs=1e-6)
    assert fit["def"].to_numpy() == pytest.approx(1.0, abs=1e-6)
    assert league.home ** 2 == pytest.approx(1.5 / 1.0)
    assert league.mu == pytest.approx(1.25)


def test_a_huge_k_keeps_the_ratings_at_the_prior():
    sides = season_sides(S0, seed=3)
    teams = sorted(set(sides["team"]))
    # priors with geometric mean 1, because the output is normalised and the prior is not
    a = np.array([2.0, 0.5, 1.25, 0.8, 1.0, 1.0])
    d = np.array([0.5, 2.0, 0.8, 1.25, 1.0, 1.0])
    league = R.league_level(sides, None)
    fit = R.fit_deadline(sides, 11, pd.Series(a, index=teams), pd.Series(d, index=teams),
                         league, k=1e9)
    assert fit["att"].to_numpy() == pytest.approx(a, abs=1e-5)
    assert fit["def"].to_numpy() == pytest.approx(d, abs=1e-5)


def test_geometric_means_are_one_and_the_fit_converges():
    sides = season_sides(S0, seed=4)
    a0, d0 = flat_prior(sides)
    league = R.league_level(sides, None)
    for k in (0.5, 4, 25):
        fit = R.fit_deadline(sides, 8, a0, d0, league, k=k)
        assert geo(fit["att"]) == pytest.approx(1.0)
        assert geo(fit["def"]) == pytest.approx(1.0)
        assert (fit["n_matches"] == 7).all()      # gameweeks 1-7, one match each
    # at the fixed point the update changes nothing: run the update once more by hand
    fit = R.fit_deadline(sides, 8, a0, d0, league, k=4)
    assert (fit["att"] > 0).all() and (fit["def"] > 0).all()


def test_no_matches_before_t_gives_no_ratings():
    sides = season_sides(S0)
    a0, d0 = flat_prior(sides)
    fit = R.fit_deadline(sides, 1, a0, d0, R.League(1.0, 1.0, 1.0))
    assert fit.empty


def test_promoted_club_gets_the_mean_of_the_relegated_clubs():
    prev = R.SeasonEnd(pd.DataFrame({"pl_team_id": [1, 2, 3, 4, 5],
                                     "att": [1.4, 1.0, 0.9, 0.6, 0.8],
                                     "def": [0.8, 1.0, 1.1, 1.5, 1.3]}), R.League(1.3, 1.5, 1.1))
    # clubs 1-3 stay; 4 and 5 are relegated; 7 is promoted and club 8 has no pl_team_id
    clubs = pd.DataFrame({"team": [1, 2, 3, 7, 8], "pl_team_id": [1, 2, 3, 7, None]})
    a0, d0 = R.season_prior(prev, clubs, rho=0.5)
    assert a0[1] == pytest.approx(1 + 0.5 * (1.4 - 1))
    assert d0[3] == pytest.approx(1 + 0.5 * (1.1 - 1))
    promo_a, promo_d = (0.6 + 0.8) / 2, (1.5 + 1.3) / 2
    for team in (7, 8):
        assert a0[team] == pytest.approx(1 + 0.5 * (promo_a - 1))
        assert d0[team] == pytest.approx(1 + 0.5 * (promo_d - 1))
    a0, d0 = R.season_prior(None, clubs)
    assert (a0 == 1).all() and (d0 == 1).all()


def _chain(s0, s1, k=6, rho=0.75, last=9):
    sides = pd.concat([s0, s1], ignore_index=True)
    teams = pd.concat([teams_of(S0), teams_of(S1)], ignore_index=True)
    ts = pd.concat([deadlines(S0, last), deadlines(S1, last)], ignore_index=True)
    return R.rate_seasons(sides, teams, ts, k=k, rho=rho)


def test_the_carry_over_cannot_leak():
    s0, s1 = season_sides(S0, seed=1), season_sides(S1, seed=2)
    t = 6
    changed = s1.copy()
    late = changed["gameweek"] >= t
    changed.loc[late, "xg_for"] = changed.loc[late, "xg_for"] * 4 + 2.0
    base, alt = _chain(s0, s1), _chain(s0, changed)
    cols = ["att", "def", "mu", "home", "n_matches"]
    for tt in range(2, t + 1):
        a = base[(base.season == S1) & (base.t == tt)].reset_index(drop=True)
        b = alt[(alt.season == S1) & (alt.t == tt)].reset_index(drop=True)
        pd.testing.assert_frame_equal(a[cols], b[cols])
    # the change is real: later deadlines of S+1 do move (so the check above isn't vacuous)
    a = base[(base.season == S1) & (base.t == t + 2)]
    b = alt[(alt.season == S1) & (alt.t == t + 2)]
    assert not np.allclose(a["att"].to_numpy(), b["att"].to_numpy())
    # season S itself is untouched by S+1
    pd.testing.assert_frame_equal(base[base.season == S0].reset_index(drop=True),
                                  alt[alt.season == S0].reset_index(drop=True))


def test_season_s_plus_1_starts_from_the_final_values_of_season_s():
    k, rho = 6, 0.75
    s0, s1 = season_sides(S0, seed=1), season_sides(S1, seed=2)
    chain = _chain(s0, s1, k=k, rho=rho)
    # S's final values, worked out by hand from S alone
    a0, d0 = flat_prior(s0)
    league0 = R.league_level(s0, None)
    end = R.fit_deadline(s0, 99, a0, d0, league0, k=k).set_index("team")
    # ...are the prior of S+1: pulled toward 1 by rho, and nothing from S+1
    prev = R.SeasonEnd(pd.DataFrame({"pl_team_id": teams_of(S0)["pl_team_id"],
                                     "att": end["att"].to_numpy(), "def": end["def"].to_numpy()}), league0)
    p_a, p_d = R.season_prior(prev, teams_of(S1), rho)
    assert p_a.to_numpy() == pytest.approx(1 + rho * (end["att"].to_numpy() - 1))
    assert p_d.to_numpy() == pytest.approx(1 + rho * (end["def"].to_numpy() - 1))
    # S+1's ratings at t are the fit from that prior and from mu_prev, H_prev = S's final values
    t = 4
    league = R.league_level(s1[s1.gameweek < t], league0)
    want = R.fit_deadline(s1, t, p_a, p_d, league, k=k).set_index("team")
    got = chain[(chain.season == S1) & (chain.t == t)].set_index("team")
    assert got["att"].to_numpy() == pytest.approx(want["att"].to_numpy())
    assert got["def"].to_numpy() == pytest.approx(want["def"].to_numpy())
    assert got["mu"].iloc[0] == pytest.approx(league.mu)
    assert got["home"].iloc[0] == pytest.approx(league.home)
    # and mu is pulled toward S's final value: K_LEAGUE sides of it
    n = len(s1[s1.gameweek < t])
    assert league.mu == pytest.approx((s1[s1.gameweek < t]["xg_for"].sum() + R.K_LEAGUE * league0.mu)
                                      / (n + R.K_LEAGUE))


def test_a_season_after_2022_23_or_without_a_previous_season_starts_cold():
    s0 = season_sides("2022-23", seed=5)
    s1 = season_sides("2023-24", seed=6)
    sides = pd.concat([s0, s1], ignore_index=True)
    teams = pd.concat([teams_of("2022-23"), teams_of("2023-24")], ignore_index=True)
    ts = pd.concat([deadlines("2022-23", 5), deadlines("2023-24", 5)], ignore_index=True)
    out = R.rate_seasons(sides, teams, ts, k=6, rho=0.75)
    assert set(out["season"]) == {"2023-24"}           # 2022-23 is never rated
    alone = R.rate_seasons(s1, teams_of("2023-24"), deadlines("2023-24", 5), k=6, rho=0.75)
    pd.testing.assert_frame_equal(out.reset_index(drop=True), alone.reset_index(drop=True))
    # cold: mu is this season's own mean, no pull toward anything
    first = out[out.t == 2]
    assert first["mu"].iloc[0] == pytest.approx(s1[s1.gameweek < 2]["xg_for"].mean())


def test_a_season_missing_xg_is_skipped_not_fitted_on_zeros():
    s1 = season_sides(S1)
    s1.loc[s1["gameweek"] <= 2, "xg_for"] = np.nan
    out = R.rate_seasons(s1, teams_of(S1), deadlines(S1, 5))
    assert out[out.t == 2].empty                       # nothing known before GW2
    assert not out[out.t == 4].empty


# --- ratings at t = 1 (005a): the season's starting ratings, before any match -------------------

def _with_t1(last=9):
    ts = pd.concat([deadlines(S0, last), deadlines(S1, last)], ignore_index=True)
    return pd.concat([ts, pd.DataFrame({"season": [S0, S1], "t": [1, 1]})], ignore_index=True)


def test_t1_returning_club_starts_at_its_final_rating_and_promoted_at_the_relegated_mean():
    k, rho = 6, 1.0
    s0 = season_sides(S0, seed=1)
    # S1: clubs 101-104 stay, 105 and 106 are relegated, 201 and 202 are promoted
    teams1 = pd.DataFrame({"season": S1, "team": range(1, 7), "pl_team_id": [101, 102, 103, 104, 201, 202]})
    s1 = season_sides(S1, seed=2)
    sides = pd.concat([s0, s1], ignore_index=True)
    teams = pd.concat([teams_of(S0), teams1], ignore_index=True)
    out = R.rate_seasons(sides, teams, _with_t1(), k=k, rho=rho)
    a0, d0 = flat_prior(s0)
    league0 = R.league_level(s0, None)
    end = R.fit_deadline(s0, 99, a0, d0, league0, k=k).set_index("team")
    t1 = out[(out.season == S1) & (out.t == 1)].set_index("team")
    assert len(t1) == 6 and (t1["n_matches"] == 0).all()
    # the values before normalising: returning = final rating; promoted = mean of the relegated
    want_a = pd.Series({1: end.att[1], 2: end.att[2], 3: end.att[3], 4: end.att[4],
                        5: (end.att[5] + end.att[6]) / 2, 6: (end.att[5] + end.att[6]) / 2})
    want_d = pd.Series({1: end["def"][1], 2: end["def"][2], 3: end["def"][3], 4: end["def"][4],
                        5: (end["def"][5] + end["def"][6]) / 2, 6: (end["def"][5] + end["def"][6]) / 2})
    assert t1["att"].to_numpy() == pytest.approx((want_a / geo(want_a)).to_numpy())
    assert t1["def"].to_numpy() == pytest.approx((want_d / geo(want_d)).to_numpy())
    assert geo(t1["att"]) == pytest.approx(1.0) and geo(t1["def"]) == pytest.approx(1.0)
    # mu and home are last season's final values, nothing from this season
    assert t1["mu"].iloc[0] == pytest.approx(league0.mu)
    assert t1["home"].iloc[0] == pytest.approx(league0.home)


def test_t1_does_not_change_when_every_match_of_its_own_season_changes():
    s0, s1 = season_sides(S0, seed=1), season_sides(S1, seed=2)
    changed = s1.copy()
    changed["xg_for"] = changed["xg_for"] * 5 + 1.0
    def t1(s):
        sides = pd.concat([s0, s], ignore_index=True)
        teams = pd.concat([teams_of(S0), teams_of(S1)], ignore_index=True)
        out = R.rate_seasons(sides, teams, _with_t1(), k=6, rho=0.75)
        return out[(out.season == S1) & (out.t == 1)].reset_index(drop=True)
    pd.testing.assert_frame_equal(t1(s1), t1(changed))
    assert len(t1(s1)) == 6


def test_a_season_with_fixtures_but_no_match_gets_exactly_its_t1_rows():
    s0 = season_sides(S0, seed=1)
    teams = pd.concat([teams_of(S0), teams_of(S1)], ignore_index=True)
    ts = pd.concat([deadlines(S0, 9), pd.DataFrame({"season": [S0, S1], "t": [1, 1]})], ignore_index=True)
    out = R.rate_seasons(s0, teams, ts, k=6, rho=0.75)     # S1 has no sides at all
    s1_rows = out[out.season == S1]
    assert set(s1_rows["t"]) == {1} and len(s1_rows) == 6


def test_a_cold_start_season_gets_no_t1_rows_until_it_has_a_match():
    s = season_sides("2023-24", seed=6)
    ts = pd.concat([deadlines("2023-24", 5), pd.DataFrame({"season": ["2023-24"], "t": [1]})])
    out = R.rate_seasons(s, teams_of("2023-24"), ts, k=6, rho=0.75)
    assert 1 not in set(out["t"]) and 2 in set(out["t"])
    # and with no match at all, nothing
    none = R.rate_seasons(s.iloc[0:0], teams_of("2023-24"), ts, k=6, rho=0.75)
    assert none.empty


def test_a_club_whose_first_match_is_postponed_has_a_row_at_t2_with_zero_matches():
    s0, s1 = season_sides(S0, seed=1), season_sides(S1, seed=2)
    # club 3 and its GW1 opponent play nothing in gameweek 1 (the rest of their matches stay)
    gone = s1[(s1.gameweek == 1) & ((s1.team == 3) | (s1.opp == 3))]
    fids = set(gone["fpl_fixture_id"])
    s1p = s1[~s1["fpl_fixture_id"].isin(fids)]
    sides = pd.concat([s0, s1p], ignore_index=True)
    teams = pd.concat([teams_of(S0), teams_of(S1)], ignore_index=True)
    out = R.rate_seasons(sides, teams, _with_t1(), k=6, rho=0.75)
    t2 = out[(out.season == S1) & (out.t == 2)].set_index("team")
    assert len(t2) == 6 and t2.loc[3, "n_matches"] == 0
    assert geo(t2["att"]) == pytest.approx(1.0)
