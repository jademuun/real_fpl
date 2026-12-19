"""Schedule-adjusted club ratings (task 005). Pure functions: DataFrames in, DataFrames out.

The model, for side s in match m against opponent o:

    expected xG(s, m) = mu x att_s x def_o x (H if s is at home, else 1/H)

att > 1: the club creates more xG than average against the same defences. def > 1: it concedes
more than average against the same attacks. Plain season averages mix a club's own quality with
how soft its opponents were; this separates the two.

The ratings are fitted at every deadline t of a season on that season's settled league matches
with gameweek < t (the cut-off `team_latest` uses), and nothing else: not a match from t on, and
nothing from a later season. Last season's FINAL ratings (and league level) are the starting point
(the "prior"), pulled toward 1 by RHO; the prior's weight is K matches. That carry-over is the
only thing that crosses a season boundary, and it only ever looks backwards.

Why a prior at all: early in a season a club has 1-3 matches, so its own numbers are mostly noise.
2022-23 is never used (its xG is fake zeros for 136 fixtures), so 2023-24 starts cold.

Input `sides`: one row per club per settled league match, columns
    season, fpl_fixture_id, gameweek, team, opp, is_home (1/0), xg_for
(xg_for = the club's own xG in that match; the opponent's row carries what this club conceded).
`teams`: season, team, pl_team_id (a club's identity across seasons; `team` is per season).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# How many sides' worth of data last season's league level counts for (mu, and the home and away
# means inside H). Fixed by the spec, not tuned.
K_LEAGUE = 100

# Chosen on 2024-25 team xG only (`git show 1112bdd:scripts/experiment_ratings.py`, --grid; the
# table is in docs/modelling.md). K: the prior's weight, in matches. RHO: how much of last season's
# deviation from average carries over (1 = all of it, 0.5 = half).
K = 25
RHO = 1.0

# 2022-23's xG is wrong (zeros where unknown), so it is never a rating season nor a starting point.
NEVER_RATED = ("2022-23",)

MAX_ROUNDS = 200
TOLERANCE = 1e-6


@dataclass(frozen=True)
class League:
    """League level: mean xG per side, and the home and away means whose ratio gives H."""
    mu: float
    home_mean: float
    away_mean: float

    @property
    def home(self) -> float:
        """H: how much more a home side creates than an average side (away creates 1/H)."""
        return float(np.sqrt(self.home_mean / self.away_mean))


@dataclass(frozen=True)
class SeasonEnd:
    """What the next season starts from: every club's final rating and the league level."""
    ratings: pd.DataFrame          # pl_team_id, att, def (clubs without a pl_team_id left out)
    league: League


def previous_season(season: str) -> str:
    """'2024-25' -> '2023-24'."""
    y = int(season[:4]) - 1
    return f"{y}-{str(y + 1)[2:]}"


def attach_opponent(team_match: pd.DataFrame) -> pd.DataFrame:
    """Add `opp` to one-row-per-club-per-match data, from the other row of the same fixture."""
    other = team_match[["season", "fpl_fixture_id", "team"]].rename(columns={"team": "opp"})
    m = team_match.merge(other, on=["season", "fpl_fixture_id"])
    return m[m["team"] != m["opp"]].reset_index(drop=True)


def league_level(sides: pd.DataFrame, prev: League | None, k_league: float = K_LEAGUE) -> League:
    """Mean xG per side, home and away, from this season's matches so far.

    With a previous season, its final values count as k_league sides of data (half of them home,
    half away): mu = (sum this season + k_league x mu_prev) / (sides + k_league). Without one
    (a cold start), this season's matches only.
    """
    xg = sides["xg_for"].to_numpy(float)
    home = sides["is_home"].to_numpy(bool)
    n, nh, na = len(xg), int(home.sum()), int((~home).sum())
    sh, sa = float(xg[home].sum()), float(xg[~home].sum())
    if prev is None:
        mu = float(xg.mean())
        hm = sh / nh if nh else mu
        am = sa / na if na else mu
        return League(mu, hm, am)
    half = k_league / 2
    return League((float(xg.sum()) + k_league * prev.mu) / (n + k_league),
                  (sh + half * prev.home_mean) / (nh + half),
                  (sa + half * prev.away_mean) / (na + half))


def fit_deadline(sides: pd.DataFrame, t: int, a0: pd.Series, d0: pd.Series, league: League,
                 k: float = K, all_teams=None) -> pd.DataFrame:
    """Ratings at deadline t: a Poisson fit with a prior, on matches with gameweek < t.

    att_i <- (xG for_i + k a0_i)     / (sum over i's matches of mu x def_opp x H_side + k)
    def_j <- (xG against_j + k d0_j) / (sum over j's matches of mu x att_opp x H_opp_side + k)

    iterated from the prior until nothing moves by more than TOLERANCE (MAX_ROUNDS at most), then
    each set is divided by its geometric mean so both average 1. `league` is the league level AT
    this deadline (see league_level), so it must have been built from the same matches. `a0`/`d0`
    are indexed by team; a club missing from them starts at 1. Returns team, att, def, n_matches
    (empty if there are no matches before t and no `all_teams`).

    `all_teams` (task 005a): every club of the season. A club with no settled match before t (a
    postponed GW1, or t = 1 itself) still gets a row: with no matches its update gives exactly its
    prior, so it takes part in the normalisation and adds nothing else. At t = 1 nobody has a
    match, and the result is the season's starting ratings.
    """
    s = sides[sides["gameweek"] < t]
    teams = pd.Index(sorted(set(s["team"]) | set(s["opp"]) | set(all_teams if all_teams is not None else ())))
    if len(teams) == 0:
        return pd.DataFrame({"team": [], "att": [], "def": [], "n_matches": []})
    ti = teams.get_indexer(s["team"])
    oi = teams.get_indexer(s["opp"])
    xg = s["xg_for"].to_numpy(float)
    h = league.home
    side = np.where(s["is_home"].to_numpy(bool), h, 1.0 / h)
    n = len(teams)
    p_a = a0.reindex(teams).fillna(1.0).to_numpy(float)
    p_d = d0.reindex(teams).fillna(1.0).to_numpy(float)
    xg_for = np.bincount(ti, weights=xg, minlength=n)
    xg_against = np.bincount(oi, weights=xg, minlength=n)
    att, dfn = p_a.copy(), p_d.copy()
    for _ in range(MAX_ROUNDS):
        new_att = (xg_for + k * p_a) / (np.bincount(ti, weights=league.mu * dfn[oi] * side, minlength=n) + k)
        new_def = (xg_against + k * p_d) / (np.bincount(oi, weights=league.mu * new_att[ti] * side, minlength=n) + k)
        moved = max(np.abs(new_att - att).max(), np.abs(new_def - dfn).max())
        att, dfn = new_att, new_def
        if moved <= TOLERANCE:
            break
    # Normalise once, after convergence. The priors themselves are not rescaled.
    att = att / np.exp(np.log(att).mean())
    dfn = dfn / np.exp(np.log(dfn).mean())
    return pd.DataFrame({"team": teams, "att": att, "def": dfn,
                         "n_matches": np.bincount(ti, minlength=n)})


def season_prior(prev: SeasonEnd | None, clubs: pd.DataFrame,
                 rho: float = RHO) -> tuple[pd.Series, pd.Series]:
    """Starting ratings (a0, d0) per club (index `team`) of a season.

    A returning club: last season's final rating pulled toward 1, a0 = 1 + rho (a_end - 1). A
    promoted club (no pl_team_id, or none in last season's table) gets the mean of last season's
    relegated clubs' final ratings (those not in this season), pulled the same way. A cold start
    (no previous season) is 1 for everyone.
    """
    clubs = clubs.drop_duplicates("team").set_index("team")
    a0 = pd.Series(1.0, index=clubs.index)
    d0 = pd.Series(1.0, index=clubs.index)
    if prev is None:
        return a0, d0
    end = prev.ratings.set_index("pl_team_id")
    here = set(clubs["pl_team_id"].dropna().astype(int))
    relegated = end[~end.index.isin(here)]
    promo_a = relegated["att"].mean() if len(relegated) else 1.0
    promo_d = relegated["def"].mean() if len(relegated) else 1.0
    for team, pl in clubs["pl_team_id"].items():
        if pd.notna(pl) and int(pl) in end.index:
            a_end, d_end = end.at[int(pl), "att"], end.at[int(pl), "def"]
        else:
            a_end, d_end = promo_a, promo_d
        a0[team] = 1 + rho * (a_end - 1)
        d0[team] = 1 + rho * (d_end - 1)
    return a0, d0


def rate_season(sides: pd.DataFrame, teams: pd.DataFrame, ts, prev: SeasonEnd | None,
                k: float = K, rho: float = RHO) -> tuple[pd.DataFrame, SeasonEnd]:
    """One season, deadline by deadline. `sides` and `teams` are this season's only.

    Returns (ratings per (t, team): t, team, pl_team_id, att, def, mu, home, n_matches; and the
    SeasonEnd for next season). The end ratings use every gameweek of the season, i.e. t one past
    the last gameweek.
    """
    a0, d0 = season_prior(prev, teams, rho)
    pl = teams.drop_duplicates("team").set_index("team")["pl_team_id"]
    out = []
    t_end = int(sides["gameweek"].max()) + 1 if len(sides) else 1
    clubs = list(a0.index)
    for t in sorted(set(ts) | {t_end}):
        before = sides[sides["gameweek"] < t]
        # A cold-start season has nothing to rate until it has a match. One with a previous
        # season is rated from its first deadline on, with its starting ratings (n_matches 0).
        if before.empty and prev is None:
            continue
        league = league_level(before, prev.league if prev else None)
        r = fit_deadline(sides, t, a0, d0, league, k, all_teams=clubs)
        r.insert(0, "t", t)
        r["pl_team_id"] = r["team"].map(pl).astype("Int64")
        r["mu"], r["home"] = league.mu, league.home
        out.append(r)
        if t == t_end:
            end = SeasonEnd(r.dropna(subset=["pl_team_id"])[["pl_team_id", "att", "def"]]
                            .astype({"pl_team_id": int}).reset_index(drop=True), league)
    cols = ["t", "team", "pl_team_id", "att", "def", "mu", "home", "n_matches"]
    if not out:
        return pd.DataFrame(columns=cols), SeasonEnd(pd.DataFrame(columns=["pl_team_id", "att", "def"]),
                                                     League(1.0, 1.0, 1.0))
    ratings = pd.concat(out, ignore_index=True)[cols]
    ratings = ratings[ratings["t"].isin(set(ts))].reset_index(drop=True)
    return ratings, end


def rate_seasons(sides: pd.DataFrame, teams: pd.DataFrame, ts: pd.DataFrame,
                 k: float = K, rho: float = RHO) -> pd.DataFrame:
    """Every season in `sides` after 2022-23, in order, each starting from the one before.

    `ts`: season, t (the deadlines to rate). A season whose previous season isn't among those
    rated (not in the data, or 2022-23) starts cold. Never a hard-coded list of seasons. A season
    counts as soon as `ts` has a deadline for it (even with no match settled yet), so a season with
    fixtures gets its t = 1 rows before its first match.
    Returns season, t, team, pl_team_id, att, def, mu, home, n_matches.
    """
    sides = sides.dropna(subset=["xg_for", "gameweek"])
    seasons = sorted(s for s in set(sides["season"]) | set(ts["season"]) if s not in NEVER_RATED)
    ends: dict[str, SeasonEnd] = {}
    out = []
    for s in seasons:
        prev = ends.get(previous_season(s))
        r, ends[s] = rate_season(sides[sides["season"] == s], teams[teams["season"] == s],
                                 ts.loc[ts["season"] == s, "t"], prev, k, rho)
        r.insert(0, "season", s)
        out.append(r)
    cols = ["season", "t", "team", "pl_team_id", "att", "def", "mu", "home", "n_matches"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)

