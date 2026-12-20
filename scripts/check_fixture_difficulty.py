"""Task 005a: is our own fixture difficulty any good? Reported only; it decides nothing.

Run:
  uv run python scripts/check_fixture_difficulty.py ARCHIVED_FIXTURES.json.gz 2026-09-11

ARCHIVED_FIXTURES.json.gz is FPL's `fixtures/` response as the server archived it on DATE (data/raw
on the server, copied by hand; never changed or committed). Read-only: db.connect(readonly=True),
nothing is written anywhere. All three parts correlate a difficulty with what really happened, the
club's xG (the sum of its players' xG, as in 005) in a match:

  attack  : the club's xG created.    Difficulty high = hard = little xG, so the sign is flipped:
            the number reported is the correlation of (-difficulty) with xG created.
  defence : the club's xG conceded.   Difficulty high = hard = much xG conceded: no flip.

So higher is always better, and 0 means the number tells nothing.

  1. Fair: FPL's numbers as of DATE (the archived file) against ours at the first deadline after
     DATE (t), on gameweeks t+3 .. t+7, with a 95 % interval for the difference of the two
     correlations (1,000 draws of whole matches). Both clubs of a match are drawn together.
  2. All seasons from 2023-24, ours against FPL's LATEST numbers (hindsight: FPL revises them in
     season): per season and lead L = 3..7, a match in gameweek g is forecast from the ratings at
     exactly t = g - L, and left out where that t has no ratings. FPL's on the same rows.
  3. Before the season starts: 2025-26 and 2026-27 (k and rho were chosen on 2024-25), GW1-6
     forecast from the ratings at t = 1 alone, next to the ratings at t = g (which had seen the
     matches so far). Overall, and for matches with a promoted club (either side). FPL's latest.

"Ours" is the 1-10 number; "xG" next to it is the unrounded xG an average club would create
(attack) or concede (defence) in that match, to show what the rounding costs.
2026-27 is cut at gameweek 15: later matches are kept unseen for 016a.
"""

from __future__ import annotations

import gzip
import json
import sys

import numpy as np
import pandas as pd

from real_fpl import db
from real_fpl.transform import difficulty, ratings
from real_fpl.web import queries

SEASONS = ("2023-24", "2024-25", "2025-26", "2026-27")
LEADS = (3, 4, 5, 6, 7)
PRESEASON = ("2025-26", "2026-27")
PRESEASON_LAST_GW = 6
LAST_GW = {"2026-27": 15}             # kept unseen for 016a
DRAWS = 1000
SEED = 0

SIDES_SQL = """
WITH settled AS (
    SELECT f.season, f.fpl_fixture_id FROM fixtures f
    JOIN (SELECT season, fpl_fixture_id FROM player_gw GROUP BY 1, 2 HAVING SUM(minutes) > 0) m
      USING (season, fpl_fixture_id)
    WHERE f.finished = 1),
txg AS (
    SELECT g.season, g.fpl_fixture_id,
           CASE WHEN g.was_home = 1 THEN f.team_h ELSE f.team_a END AS team,
           SUM(g.expected_goals) AS xg
    FROM player_gw g JOIN fixtures f USING (season, fpl_fixture_id)
    WHERE g.season = ANY(%(seasons)s) GROUP BY 1, 2, 3)
SELECT f.season, f.fpl_fixture_id, f.gameweek, f.team_h AS team, f.team_a AS opp, 1 AS is_home,
       x.xg::double precision AS xg_for, f.team_h_difficulty AS fpl_latest
FROM fixtures f JOIN settled s USING (season, fpl_fixture_id)
LEFT JOIN txg x ON x.season = f.season AND x.fpl_fixture_id = f.fpl_fixture_id AND x.team = f.team_h
WHERE f.season = ANY(%(seasons)s)
UNION ALL
SELECT f.season, f.fpl_fixture_id, f.gameweek, f.team_a, f.team_h, 0, x.xg::double precision,
       f.team_a_difficulty
FROM fixtures f JOIN settled s USING (season, fpl_fixture_id)
LEFT JOIN txg x ON x.season = f.season AND x.fpl_fixture_id = f.fpl_fixture_id AND x.team = f.team_a
WHERE f.season = ANY(%(seasons)s)
"""


def corr(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def load(conn) -> tuple[pd.DataFrame, dict, set]:
    sides = db.read_df(conn, SIDES_SQL, {"seasons": list(SEASONS)})
    other = sides[["season", "fpl_fixture_id", "team", "xg_for"]].rename(
        columns={"team": "opp", "xg_for": "xg_against"})
    d = sides.merge(other, on=["season", "fpl_fixture_id", "opp"])
    d = d.dropna(subset=["xg_for", "xg_against", "gameweek"]).reset_index(drop=True)
    for season, last in LAST_GW.items():
        d = d[~((d["season"] == season) & (d["gameweek"] > last))]
    d = d.reset_index(drop=True)
    d["gameweek"] = d["gameweek"].astype(int)
    book = {s: queries.ratings_for(conn, s) for s in SEASONS}
    teams = db.read_df(conn, "SELECT season, fpl_team_id AS team, pl_team_id FROM teams "
                             "WHERE season = ANY(%s)", (list(SEASONS),))
    promoted = set()
    for s in SEASONS:
        prev = teams[teams["season"] == ratings.previous_season(s)]
        if prev.empty:
            continue
        for r in teams[teams["season"] == s].itertuples():
            if pd.notna(r.pl_team_id) and int(r.pl_team_id) not in set(prev["pl_team_id"].dropna().astype(int)):
                promoted.add((s, int(r.team)))
    return d, book, promoted


def add_ours(d: pd.DataFrame, book: dict, t_of, prefix: str) -> pd.DataFrame:
    """Columns {prefix}_att, _def (1-10), _att_xg, _def_xg (unrounded), NaN without a rating.
    t_of(row) gives the t to use (or None)."""
    cols = {k: [] for k in ("att", "def", "att_xg", "def_xg")}
    for r in d.itertuples():
        t = t_of(r)
        f = book[r.season].fixture_at(t, r.team, r.opp, bool(r.is_home)) if t is not None \
            else difficulty.NO_RATING
        for k, key in (("att", "attack"), ("def", "defence"), ("att_xg", "xg_for_avg"),
                       ("def_xg", "xg_against_avg")):
            cols[k].append(np.nan if f[key] is None else f[key])
    out = d.copy()
    for k, v in cols.items():
        out[f"{prefix}_{k}"] = v
    return out


def scores(d: pd.DataFrame, prefix: str, fpl: str = "fpl") -> dict[str, float]:
    """Correlations with xG, higher = better, for ours (1-10), ours (xG) and FPL, both sides."""
    return {
        "att": corr(-d[f"{prefix}_att"], d["xg_for"]), "att_xg": corr(d[f"{prefix}_att_xg"], d["xg_for"]),
        "def": corr(d[f"{prefix}_def"], d["xg_against"]), "def_xg": corr(d[f"{prefix}_def_xg"], d["xg_against"]),
        "fpl_att": corr(-d[fpl], d["xg_for"]), "fpl_def": corr(d[fpl], d["xg_against"]),
    }


def f2(x) -> str:
    return "n/a" if x is None or np.isnan(x) else f"{x:+.2f}"


def part1(d, book, archive_path, date, season):
    gws = db.read_df(conn, "SELECT gameweek, deadline_utc FROM gameweeks WHERE season = %s ORDER BY 1",
                     (season,))
    t = int(gws.loc[gws["deadline_utc"].str[:10] > date, "gameweek"].min())
    with gzip.open(archive_path, "rt") as fh:
        arch = {f["id"]: (f["team_h_difficulty"], f["team_a_difficulty"]) for f in json.load(fh)}
    m = d[(d["season"] == season) & d["gameweek"].between(t + 3, t + 7)].copy()
    m["fpl"] = [arch[r.fpl_fixture_id][0 if r.is_home else 1] if r.fpl_fixture_id in arch else np.nan
                for r in m.itertuples()]
    m = add_ours(m, book, lambda r: t, "o").dropna(subset=["o_att", "fpl"]).reset_index(drop=True)
    s = scores(m, "o")
    n_matches = m["fpl_fixture_id"].nunique()
    # 1,000 draws of whole matches: both club rows of a match are drawn together
    groups = [g.index.to_numpy() for _, g in m.groupby("fpl_fixture_id")]
    rng = np.random.default_rng(SEED)
    diffs = {k: [] for k in ("att", "def", "att_xg", "def_xg")}
    for _ in range(DRAWS):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        b = m.iloc[idx]
        for k, fk in (("att", "fpl_att"), ("def", "fpl_def"), ("att_xg", "fpl_att"), ("def_xg", "fpl_def")):
            diffs[k].append(corr(-b["o_att"] if k == "att" else b["o_att_xg"] if k == "att_xg"
                                 else b["o_def"] if k == "def" else b["o_def_xg"],
                                 b["xg_for"] if k.startswith("att") else b["xg_against"])
                            - corr(-b["fpl"] if fk == "fpl_att" else b["fpl"],
                                   b["xg_for"] if fk == "fpl_att" else b["xg_against"]))
    print(f"\n### Part 1: fair comparison, {season}, FPL as of {date}, our ratings at t = {t}, "
          f"GW{t + 3}-{t + 7}: n = {n_matches} matches, {len(m)} club-sides\n")
    print("| side | FPL | ours 1-10 | ours xG | ours 1-10 minus FPL | 95% interval | ours xG minus FPL | 95% interval |")
    print("|---|---|---|---|---|---|---|---|")
    for side, fk, k, kx in (("attack", "fpl_att", "att", "att_xg"), ("defence", "fpl_def", "def", "def_xg")):
        lo, hi = np.nanpercentile(diffs[k], [2.5, 97.5])
        lox, hix = np.nanpercentile(diffs[kx], [2.5, 97.5])
        print(f"| {side} | {f2(s[fk])} | {f2(s[k])} | {f2(s[kx])} | {f2(s[k] - s[fk])} | "
              f"[{f2(lo)}, {f2(hi)}] | {f2(s[kx] - s[fk])} | [{f2(lox)}, {f2(hix)}] |")


def part2(d, book):
    print("\n### Part 2: all seasons, ours at t = g - L against FPL's latest numbers (FPL has hindsight)\n")
    print("| season | L | n club-sides | attack FPL | attack ours | attack xG | defence FPL | defence ours | defence xG |")
    print("|---|---|---|---|---|---|---|---|---|")
    for season in SEASONS:
        ds = d[d["season"] == season]
        for lead in LEADS:
            m = add_ours(ds, book, lambda r, L=lead: r.gameweek - L if book[season].has_t(r.gameweek - L) else None, "o")
            m = m.dropna(subset=["o_att", "fpl_latest"])
            if len(m) < 3:
                print(f"| {season} | {lead} | {len(m)} | n/a | n/a | n/a | n/a | n/a | n/a |")
                continue
            s = scores(m, "o", "fpl_latest")
            print(f"| {season} | {lead} | {len(m)} | {f2(s['fpl_att'])} | {f2(s['att'])} | {f2(s['att_xg'])} | "
                  f"{f2(s['fpl_def'])} | {f2(s['def'])} | {f2(s['def_xg'])} |")


def part3(d, book, promoted):
    print("\n### Part 3: before the season starts, GW1-6: ratings at t = 1 only, against t = g "
          "(which had seen the matches so far), and FPL's latest (hindsight)\n")
    print("| season | rows | n club-sides | attack FPL | attack t=1 | attack t=1 xG | attack t=g | attack t=g xG "
          "| defence FPL | defence t=1 | defence t=1 xG | defence t=g | defence t=g xG |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for season in PRESEASON:
        ds = d[(d["season"] == season) & (d["gameweek"] <= PRESEASON_LAST_GW)]
        m = add_ours(ds, book, lambda r: 1, "p")
        m = add_ours(m, book, lambda r: r.gameweek, "g")
        m = m.dropna(subset=["p_att", "g_att", "fpl_latest"])
        has_promoted = m.apply(lambda r: (season, r.team) in promoted or (season, r.opp) in promoted, axis=1)
        for label, sub in (("all", m), ("a promoted club", m[has_promoted])):
            if len(sub) < 3:
                print(f"| {season} | {label} | {len(sub)} | n/a |")
                continue
            p, g = scores(sub, "p", "fpl_latest"), scores(sub, "g", "fpl_latest")
            print(f"| {season} | {label} | {len(sub)} | {f2(p['fpl_att'])} | {f2(p['att'])} | {f2(p['att_xg'])} | "
                  f"{f2(g['att'])} | {f2(g['att_xg'])} | {f2(p['fpl_def'])} | {f2(p['def'])} | {f2(p['def_xg'])} | "
                  f"{f2(g['def'])} | {f2(g['def_xg'])} |")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    conn = db.connect(readonly=True)
    d, book, promoted = load(conn)
    print(f"Club-sides with xG, 2026-27 up to GW{LAST_GW['2026-27']}: "
          + ", ".join(f"{s} {int((d['season'] == s).sum())}" for s in SEASONS))
    part1(d, book, sys.argv[1], sys.argv[2], SEASONS[-1])
    part2(d, book)
    part3(d, book, promoted)
